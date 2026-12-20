#!/usr/bin/env python3
"""Publish an experimental colored PointCloud2 from two Gemstone raw CSI streams."""
import argparse
import json
from pathlib import Path
import subprocess
import threading
import time

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import PointCloud2, PointField, Image
from sensor_msgs_py import point_cloud2
from orange_ball_view import render_bayer

WIDTH,HEIGHT=768,432
RAW_BYTES=1536*864*2

class Camera:
    def __init__(self,socket,video):
        self.frame=None; self.when=0.; self.seq=0; self.lock=threading.Lock(); self.stopped=False
        cmd = ['v4l2-ctl', '-d', f'/dev/video{video}', '--stream-mmap', '--stream-to=-']
        if socket:
            cmd = ['ssh', '-S', socket, 'gemstone@192.168.7.2', *cmd]
        self.proc=subprocess.Popen(cmd,stdout=subprocess.PIPE)
        self.thread=threading.Thread(target=self.loop,daemon=True);self.thread.start()
    def loop(self):
        while not self.stopped:
            data=self.proc.stdout.read(RAW_BYTES)
            if len(data)!=RAW_BYTES:
                if not self.stopped:
                    print('Kamera akışı durdu. V4L2 aygıtını ve piksel biçimini kontrol edin.', flush=True)
                self.stopped=True; return
            raw=np.frombuffer(data,dtype='<u2').reshape(864,1536)
            frame=render_bayer(raw)
            with self.lock:
                self.frame=frame;self.when=time.monotonic();self.seq+=1
    def get(self):
        with self.lock: return self.frame,self.when,self.seq
    def close(self):
        self.stopped=True;self.proc.terminate()

class StereoPublisher(Node):
    def __init__(self,args):
        super().__init__('gemstone_stereo_pointcloud')
        cal=json.loads(Path(args.calibration).read_text())
        if cal['image_size'] != [WIDTH,HEIGHT] or cal['camera_order'] != ['CSI0','CSI1']:
            raise ValueError('Calibration must match 768x432 and CSI0, CSI1 order')
        m=lambda name: np.asarray(cal[name],dtype=np.float64)
        self.maps=[cv2.initUndistortRectifyMap(m('K0'),m('D0'),m('R0'),m('P0'),(WIDTH,HEIGHT),cv2.CV_32FC1),
                   cv2.initUndistortRectifyMap(m('K1'),m('D1'),m('R1'),m('P1'),(WIDTH,HEIGHT),cv2.CV_32FC1)]
        self.q=m('Q')
        # Calibration has positive Tx and therefore negative left-minus-right disparities.
        self.min_disp=-256 if float(m('T_mm').ravel()[0])>0 else 0
        self.matcher=cv2.StereoSGBM_create(minDisparity=self.min_disp,numDisparities=256,blockSize=5,
                P1=8*25,P2=32*25,disp12MaxDiff=1,uniquenessRatio=12,speckleWindowSize=80,speckleRange=2,preFilterCap=31,
                mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
        self.right_min = 0 if self.min_disp < 0 else -256
        self.right_matcher=cv2.StereoSGBM_create(minDisparity=self.right_min,numDisparities=256,blockSize=5,
                P1=8*25,P2=32*25,disp12MaxDiff=1,uniquenessRatio=12,speckleWindowSize=80,speckleRange=2,preFilterCap=31,
                mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
        self.xgrid=np.broadcast_to(np.arange(WIDTH), (HEIGHT,WIDTH))
        self.ygrid=np.arange(HEIGHT)[:,None]
        self.cloud_pub=self.create_publisher(PointCloud2,'/gemstone/stereo/points',10)
        self.image_pub=self.create_publisher(Image,'/gemstone/stereo/left_rect',10)
        self.right_pub=self.create_publisher(Image,'/gemstone/stereo/right_rect',10)
        self.depth_pub=self.create_publisher(Image,'/gemstone/stereo/depth',10)
        self.fields=[PointField(name=n,offset=o,datatype=t,count=1) for n,o,t in [
          ('x',0,PointField.FLOAT32),('y',4,PointField.FLOAT32),('z',8,PointField.FLOAT32),('rgb',12,PointField.FLOAT32)]]
        self.left=Camera(args.socket,args.csi0);self.right=Camera(args.socket,args.csi1)
        self.last=(-1,-1);self.iterations=0;self.last_log=0
        self.timer=self.create_timer(0.05,self.process)
        self.get_logger().info('Publishing /gemstone/stereo/points, CSI0 optical frame, meters')
    def process(self):
        left,lt,li=self.left.get();right,rt,ri=self.right.get()
        if self.left.stopped or self.right.stopped:
            self.get_logger().error('Camera stream stopped');rclpy.shutdown();return
        if left is None or right is None or li==self.last[0] or ri==self.last[1] or abs(lt-rt)>.08: return
        self.last=(li,ri)
        a=cv2.remap(left,*self.maps[0],cv2.INTER_LINEAR)
        b=cv2.remap(right,*self.maps[1],cv2.INTER_LINEAR)
        gray_a=cv2.cvtColor(a,cv2.COLOR_BGR2GRAY);gray_b=cv2.cvtColor(b,cv2.COLOR_BGR2GRAY)
        disp=self.matcher.compute(gray_a,gray_b).astype(np.float32)/16
        right_disp=self.right_matcher.compute(gray_b,gray_a).astype(np.float32)/16
        match_x=np.rint(self.xgrid-disp).astype(np.int32)
        in_bounds=(match_x>=0)&(match_x<WIDTH)
        corresponding=right_disp[self.ygrid,np.clip(match_x,0,WIDTH-1)]
        consistent=in_bounds&(corresponding>self.right_min-1)&(np.abs(disp+corresponding)<=1.5)
        xyz=cv2.reprojectImageTo3D(disp,self.q)/1000.0
        valid=(disp>self.min_disp)&consistent&np.isfinite(xyz).all(axis=2)&(xyz[:,:,2]>.1)&(xyz[:,:,2]<8.0)
        cloud_valid=valid & (self.ygrid%2==0) & (self.xgrid%2==0)
        pts=xyz[cloud_valid]; colors=a[cloud_valid]
        packed=(colors[:,2].astype(np.uint32)<<16)|(colors[:,1].astype(np.uint32)<<8)|colors[:,0].astype(np.uint32)
        cloud=PointCloud2();cloud.header.stamp=self.get_clock().now().to_msg();cloud.header.frame_id='gemstone_csi0_optical';cloud.height=1;cloud.width=len(pts)
        cloud.fields=self.fields;cloud.is_bigendian=False;cloud.point_step=16;cloud.row_step=16*len(pts);cloud.is_dense=True
        out=np.empty(len(pts),dtype=[('x','<f4'),('y','<f4'),('z','<f4'),('rgb','<u4')])
        out['x']=pts[:,0];out['y']=pts[:,1];out['z']=pts[:,2];out['rgb']=packed;cloud.data=out.tobytes();self.cloud_pub.publish(cloud)
        image=Image();image.header=cloud.header;image.height=HEIGHT;image.width=WIDTH;image.encoding='bgr8';image.is_bigendian=False;image.step=WIDTH*3;image.data=a.tobytes();self.image_pub.publish(image)
        right_image=Image();right_image.header=cloud.header;right_image.height=HEIGHT;right_image.width=WIDTH;right_image.encoding='bgr8';right_image.step=WIDTH*3;right_image.data=b.tobytes();self.right_pub.publish(right_image)
        depth=xyz[:,:,2].copy(); depth[~valid]=np.nan
        depth_msg=Image();depth_msg.header=cloud.header;depth_msg.height=HEIGHT;depth_msg.width=WIDTH;depth_msg.encoding='32FC1';depth_msg.step=WIDTH*4;depth_msg.data=depth.astype('<f4').tobytes();self.depth_pub.publish(depth_msg)
        self.iterations+=1
        if time.monotonic()-self.last_log>5:
            self.get_logger().info(f'Published {len(pts)} points, arrival difference {abs(lt-rt)*1000:.0f} ms')
            self.last_log=time.monotonic()
    def close(self):self.left.close();self.right.close()

def main():
    p=argparse.ArgumentParser();p.add_argument('--socket',help='Optional SSH control socket for remote development. Default: local V4L2');p.add_argument('--csi0',type=int,required=True);p.add_argument('--csi1',type=int,required=True)
    p.add_argument('--calibration',default=str(Path(__file__).resolve().parent.parent/'model/stereo_calibration.json'))
    args=p.parse_args();rclpy.init();node=StereoPublisher(args)
    try:rclpy.spin(node)
    except KeyboardInterrupt:pass
    finally:
        node.close();node.destroy_node()
        if rclpy.ok():rclpy.shutdown()
if __name__=='__main__':main()
