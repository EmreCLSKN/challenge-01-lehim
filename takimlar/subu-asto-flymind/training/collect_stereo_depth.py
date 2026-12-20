#!/usr/bin/env python3
"""Collect synchronized rectified stereo frames and geometric depth as weak labels."""
import argparse
from pathlib import Path
import time
import numpy as np
import cv2
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image

class Recorder(Node):
 def __init__(self,out,interval,max_samples,min_depth=0.2,max_depth=7.5):
  super().__init__('fly_depth_sample_collector');self.out=out;out.mkdir(parents=True,exist_ok=True)
  self.cache={};self.interval=interval;self.max=max_samples;self.min_depth=min_depth;self.max_depth=max_depth;self.count=0;self.last=0
  for name in ('left_rect','right_rect','depth'):
   self.create_subscription(Image,'/gemstone/stereo/'+name,lambda msg,n=name:self.receive(n,msg),10)
 def receive(self,name,msg):
  key=(msg.header.stamp.sec,msg.header.stamp.nanosec)
  batch=self.cache.setdefault(key,{})
  if name=='depth': batch[name]=np.frombuffer(msg.data,dtype='<f4').reshape(msg.height,msg.width).copy()
  else: batch[name]=np.frombuffer(msg.data,dtype=np.uint8).reshape(msg.height,msg.width,3).copy()
  if len(self.cache)>30:
   for k in sorted(self.cache)[:-15]: self.cache.pop(k,None)
  if len(batch)!=3 or time.monotonic()-self.last<self.interval:return
  depth=batch['depth'];roi=depth[HEIGHT//2-30:HEIGHT//2+30,WIDTH//2-30:WIDTH//2+30]
  valid=roi[np.isfinite(roi)&(roi>0.2)&(roi<self.max_depth)]
  if len(valid)<80:return
  target=float(np.median(valid));spread=float(np.median(np.abs(valid-target)))
  if target<self.min_depth or target>self.max_depth or spread>.2*target:return
  self.count+=1;self.last=time.monotonic()
  np.savez_compressed(self.out/f'{time.time_ns()}.npz',left=cv2.resize(batch['left_rect'],(128,72)),right=cv2.resize(batch['right_rect'],(128,72)),depth_m=target,spread_m=spread,valid=len(valid))
  print(f'sample {self.count}/{self.max}: stereo={target:.2f} m (MAD {spread:.2f} m)',flush=True)
  if self.count>=self.max:rclpy.shutdown()
WIDTH,HEIGHT=768,432

def main():
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=Path('outputs/stereo_depth_samples'));p.add_argument('--interval',type=float,default=1.5);p.add_argument('--max-samples',type=int,default=60);p.add_argument('--min-depth',type=float,default=0.2);p.add_argument('--max-depth',type=float,default=7.5);a=p.parse_args()
 rclpy.init();n=Recorder(a.output,a.interval,a.max_samples,a.min_depth,a.max_depth)
 try:rclpy.spin(n)
 except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):pass
 finally:
  n.destroy_node()
  if rclpy.ok():rclpy.shutdown()
if __name__=='__main__':main()
