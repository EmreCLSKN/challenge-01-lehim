#!/usr/bin/env python3
"""Wasteye 3D donanım modeli ve stüdyo montaj görselleri üreteci (Blender 4+/5+).

Çıktılar:
  - Wasteye_kamera_kolu_ve_buzzer.stl : 3B baskıya hazır Pi Camera 3 kolu + 12 mm buzzer yuvası
  - Wasteye_tam_duzenek.stl           : Tam montaj (kasa + T3 Gemstone O1 + aktif soğutucu +
                                        Pi Camera Module 3 + MIPI CSI-2 kablo + 12 mm buzzer + kol)
  - --render-dizini verilirse         : montaj_tam.png ve montaj_patlatilmis.png stüdyo render'ları

Çalıştırma:
    blender --background --python donanim/model_uret.py -- --cikti donanim --render-dizini /tmp/w3d
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import bmesh
import bpy
from mathutils import Euler, Matrix, Vector


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    p = argparse.ArgumentParser()
    p.add_argument("--cikti", type=Path, default=Path(__file__).resolve().parent)
    p.add_argument("--render-dizini", type=Path, default=None)
    return p.parse_args(argv)


def clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    scene.unit_settings.scale_length = 0.001  # 1 Blender birimi = 1 mm


def make_mat(name, color, metallic=0.0, roughness=0.45, coat=0.0):
    m = bpy.data.materials.new(name)
    if not m.use_nodes:
        m.use_nodes = True
    bsdf = m.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (*color, 1.0)
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = roughness
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = coat
    return m


def link_obj(obj, col):
    col.objects.link(obj)
    return obj


def set_mat(obj, mat):
    obj.data.materials.clear()
    obj.data.materials.append(mat)
    return obj


def add_box(name, size, center, col, mat, rot=(0, 0, 0), bevel=0.0):
    mesh = bpy.data.meshes.new(name)
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    bmesh.ops.scale(bm, vec=size, verts=bm.verts)
    if bevel > 0:
        bmesh.ops.bevel(bm, geom=list(bm.edges), offset=bevel, segments=2, affect="EDGES", clamp_overlap=True)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    obj.location = center
    obj.rotation_euler = rot
    set_mat(obj, mat)
    return link_obj(obj, col)


def add_cyl(name, radius, depth, center, col, mat, rot=(0, 0, 0), verts=32):
    mesh = bpy.data.meshes.new(name)
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=verts,
                          radius1=radius, radius2=radius, depth=depth)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    obj.location = center
    obj.rotation_euler = rot
    set_mat(obj, mat)
    return link_obj(obj, col)


def add_tube(name, r_outer, r_inner, depth, center, col, mat, rot=(0, 0, 0), segs=36):
    """İçi boş silindir (fan gövdesi, buzzer yuvası, vida pulu vb.)."""
    mesh = bpy.data.meshes.new(name)
    bm = bmesh.new()
    h = depth / 2.0
    rings = []
    for z in (-h, h):
        out_r, in_r = [], []
        for i in range(segs):
            a = 2.0 * math.pi * i / segs
            ca, sa = math.cos(a), math.sin(a)
            out_r.append(bm.verts.new((r_outer * ca, r_outer * sa, z)))
            in_r.append(bm.verts.new((r_inner * ca, r_inner * sa, z)))
        rings.append((out_r, in_r))
    (ob, ib), (ot, it) = rings
    for i in range(segs):
        j = (i + 1) % segs
        bm.faces.new((ob[i], ob[j], ot[j], ot[i]))
        bm.faces.new((ib[j], ib[i], it[i], it[j]))
        bm.faces.new((ot[i], ot[j], it[j], it[i]))
        bm.faces.new((ob[j], ob[i], ib[i], ib[j]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    obj.location = center
    obj.rotation_euler = rot
    set_mat(obj, mat)
    return link_obj(obj, col)


def add_knurled_knob(name, radius, depth, center, col, mat, rot=(0, 0, 0), teeth=18):
    mesh = bpy.data.meshes.new(name)
    bm = bmesh.new()
    h = depth / 2.0
    n = teeth * 2
    bot, top = [], []
    for i in range(n):
        a = 2.0 * math.pi * i / n
        r = radius if i % 2 == 0 else radius * 0.90
        bot.append(bm.verts.new((r * math.cos(a), r * math.sin(a), -h)))
        top.append(bm.verts.new((r * math.cos(a), r * math.sin(a), h)))
    for i in range(n):
        j = (i + 1) % n
        bm.faces.new((bot[i], bot[j], top[j], top[i]))
    bm.faces.new(list(reversed(bot)))
    bm.faces.new(top)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    obj.location = center
    obj.rotation_euler = rot
    set_mat(obj, mat)
    return link_obj(obj, col)


def add_ribbon_curve(name, pts, width, thickness, col, mat):
    """Pürüzsüz MIPI CSI-2 FFC şerit kablo (kesiti dikdörtgen eğri)."""
    curve = bpy.data.curves.new(name, type="CURVE")
    curve.dimensions = "3D"
    curve.resolution_u = 20
    sp = curve.splines.new("POLY")
    # Catmull-Rom alt örnekleme ile akıcı eğri
    dense = []
    pvec = [Vector(p) for p in pts]
    for i in range(len(pvec) - 1):
        p0 = pvec[max(0, i - 1)]
        p1 = pvec[i]
        p2 = pvec[i + 1]
        p3 = pvec[min(len(pvec) - 1, i + 2)]
        steps = 12
        for s in range(steps):
            t = s / steps
            t2, t3 = t * t, t * t * t
            pt = 0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2 + (-p0 + 3 * p1 - 3 * p2 + p3) * t3)
            dense.append(pt)
    dense.append(pvec[-1])

    # Şerit kesitini elle mesh olarak süpür (şerit genişliği X ekseninde sabit kalsın)
    mesh = bpy.data.meshes.new(name)
    bm = bmesh.new()
    hw, ht = width / 2.0, thickness / 2.0
    rings = []
    for i, p in enumerate(dense):
        tang = (dense[min(len(dense) - 1, i + 1)] - dense[max(0, i - 1)]).normalized()
        side = Vector((1, 0, 0))
        norm = tang.cross(side).normalized()
        side = norm.cross(tang).normalized()
        v0 = bm.verts.new(p - side * hw - norm * ht)
        v1 = bm.verts.new(p + side * hw - norm * ht)
        v2 = bm.verts.new(p + side * hw + norm * ht)
        v3 = bm.verts.new(p - side * hw + norm * ht)
        rings.append((v0, v1, v2, v3))
    for i in range(len(rings) - 1):
        a, b = rings[i], rings[i + 1]
        for k in range(4):
            kn = (k + 1) % 4
            bm.faces.new((a[k], a[kn], b[kn], b[k]))
    bm.faces.new(list(reversed(rings[0])))
    bm.faces.new(rings[-1])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(mesh)
    bm.free()
    bpy.data.curves.remove(curve)
    obj = bpy.data.objects.new(name, mesh)
    set_mat(obj, mat)
    return link_obj(obj, col)


def add_wire(name, pts, radius, col, mat):
    """Yuvarlak kablo (buzzer GPIO telleri / fan kablosu)."""
    pvec = [Vector(p) for p in pts]
    dense = []
    for i in range(len(pvec) - 1):
        p0, p1 = pvec[max(0, i - 1)], pvec[i]
        p2, p3 = pvec[i + 1], pvec[min(len(pvec) - 1, i + 2)]
        for s in range(10):
            t = s / 10.0
            t2, t3 = t * t, t * t * t
            pt = 0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2 + (-p0 + 3 * p1 - 3 * p2 + p3) * t3)
            dense.append(pt)
    dense.append(pvec[-1])
    mesh = bpy.data.meshes.new(name)
    bm = bmesh.new()
    segs = 10
    rings = []
    for i, p in enumerate(dense):
        tang = (dense[min(len(dense) - 1, i + 1)] - dense[max(0, i - 1)]).normalized()
        ref = Vector((0, 0, 1)) if abs(tang.z) < 0.9 else Vector((1, 0, 0))
        u = tang.cross(ref).normalized()
        v = tang.cross(u).normalized()
        ring = []
        for s in range(segs):
            a = 2.0 * math.pi * s / segs
            ring.append(bm.verts.new(p + (u * math.cos(a) + v * math.sin(a)) * radius))
        rings.append(ring)
    for i in range(len(rings) - 1):
        a, b = rings[i], rings[i + 1]
        for s in range(segs):
            sn = (s + 1) % segs
            bm.faces.new((a[s], a[sn], b[sn], b[s]))
    bm.faces.new(list(reversed(rings[0])))
    bm.faces.new(rings[-1])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    set_mat(obj, mat)
    return link_obj(obj, col)


def import_stl(path: Path, name: str, col, mat):
    before = set(bpy.data.objects)
    bpy.ops.wm.stl_import(filepath=str(path), global_scale=1.0)
    created = [o for o in bpy.data.objects if o not in before]
    obj = created[0]
    obj.name = name
    for c in list(obj.users_collection):
        c.objects.unlink(obj)
    col.objects.link(obj)
    set_mat(obj, mat)
    return obj


def export_collection_stl(cols, out_path: Path, decimate_heavy=False):
    bpy.ops.object.select_all(action="DESELECT")
    temp_copies = []
    for col in cols:
        for obj in col.objects:
            if obj.type != "MESH":
                continue
            dup = obj.copy()
            dup.data = obj.data.copy()
            bpy.context.scene.collection.objects.link(dup)
            if decimate_heavy and len(dup.data.polygons) > 10000:
                mod = dup.modifiers.new("Decimate", "DECIMATE")
                mod.ratio = 0.55
                bpy.context.view_layer.objects.active = dup
                bpy.ops.object.modifier_apply(modifier=mod.name)
            temp_copies.append(dup)
    bpy.ops.object.select_all(action="DESELECT")
    for dup in temp_copies:
        dup.select_set(True)
    bpy.context.view_layer.objects.active = temp_copies[0]
    bpy.ops.wm.stl_export(filepath=str(out_path), export_selected_objects=True,
                          global_scale=1.0, ascii_format=False)
    for dup in temp_copies:
        mesh = dup.data
        bpy.data.objects.remove(dup, do_unlink=True)
        bpy.data.meshes.remove(mesh, do_unlink=True)


def build_assembly(base_dir: Path):
    # Malzemeler (mat karbon siyah kasa + koyu turkuaz PETG kol + parlak alüminyum soğutucu)
    m_case = make_mat("Kasa_Siyah", (0.036, 0.042, 0.050), metallic=0.08, roughness=0.40, coat=0.18)
    m_lid = make_mat("Kapak_Siyah", (0.046, 0.052, 0.062), metallic=0.08, roughness=0.35, coat=0.22)
    m_arm = make_mat("Kamera_Kolu_Turkuaz", (0.025, 0.28, 0.25), metallic=0.05, roughness=0.32, coat=0.22)
    m_pcb = make_mat("Gemstone_PCB", (0.022, 0.065, 0.075), metallic=0.14, roughness=0.26, coat=0.30)
    m_picam_pcb = make_mat("PiCam_PCB", (0.028, 0.28, 0.11), metallic=0.08, roughness=0.28, coat=0.30)
    m_alu = make_mat("Sogutucu_Aluminyum", (0.82, 0.86, 0.90), metallic=0.94, roughness=0.20)
    m_fan = make_mat("Fan_Siyah", (0.045, 0.050, 0.058), metallic=0.12, roughness=0.30)
    m_steel = make_mat("Celik_Port", (0.84, 0.87, 0.90), metallic=0.96, roughness=0.16)
    m_gold = make_mat("Altin_Pin", (0.95, 0.72, 0.18), metallic=0.96, roughness=0.18)
    m_chip = make_mat("SoC_Siyah", (0.032, 0.036, 0.042), metallic=0.18, roughness=0.25)
    m_ribbon = make_mat("CSI_Serit_Turuncu", (0.86, 0.36, 0.03), metallic=0.24, roughness=0.24, coat=0.35)
    m_lens = make_mat("Lens_Cam", (0.02, 0.14, 0.38), metallic=0.12, roughness=0.03, coat=0.95)
    m_buzzer = make_mat("Buzzer_Siyah", (0.032, 0.036, 0.044), metallic=0.08, roughness=0.26, coat=0.28)
    m_red = make_mat("Kablo_Kirmizi", (0.82, 0.08, 0.07), metallic=0.0, roughness=0.36)
    m_blue = make_mat("USB3_Mavi", (0.06, 0.32, 0.88), metallic=0.0, roughness=0.30)
    m_white = make_mat("Konnektor_Beyaz", (0.88, 0.88, 0.86), metallic=0.0, roughness=0.34)

    # Koleksiyonlar (patlatılmış görünümde katman katman ayırmak için)
    cols = {}
    for cname in ["taban", "o1_kart", "sogutucu", "kapak", "kol_buzzer_baski", "buzzer_modul", "picam_modul", "kablolar"]:
        c = bpy.data.collections.new(cname)
        bpy.context.scene.collection.children.link(c)
        cols[cname] = c

    # 1. MEVCUT TABAN VE KAPAK STL'LERİ
    import_stl(base_dir / "Wasteye_kutu_taban.stl", "Wasteye_Kutu_Taban", cols["taban"], m_case)
    kapak = import_stl(base_dir / "Wasteye_kutu_kapak.stl", "Wasteye_Kutu_Kapak", cols["kapak"], m_lid)
    kapak.location = (0.0, 0.0, 32.2)

    # 4 köşe M3 paslanmaz vida başı (kapak üstü)
    for idx, (vx, vy) in enumerate([(3.8, 3.8), (105.2, 3.8), (3.8, 91.8), (105.2, 91.8)]):
        add_cyl(f"Vida_M3_{idx}", 2.7, 2.0, (vx, vy, 36.2), cols["kapak"], m_steel, verts=20)

    # 2. T3 GEMSTONE O1 KARTI (85 x 85 x 1.6 mm, iç yükselticiler üzerinde)
    add_box("O1_PCB", (85.0, 85.0, 1.6), (48.5, 49.0, 5.8), cols["o1_kart"], m_pcb, bevel=0.4)
    for idx, (mx, my) in enumerate([(10.0, 11.5), (82.0, 11.5), (10.0, 82.0), (82.0, 82.0)]):
        add_tube(f"O1_Delik_{idx}", 2.6, 1.4, 1.7, (mx, my, 5.8), cols["o1_kart"], m_gold, segs=20)
    # TI AM67A SoC + LPDDR4 + eMMC + Wi-Fi RF kalkanı
    add_box("TI_AM67A_SoC", (23.0, 23.0, 2.0), (64.0, 58.0, 7.6), cols["o1_kart"], m_chip, bevel=0.3)
    add_box("LPDDR4_RAM", (14.5, 11.0, 1.4), (40.5, 58.0, 7.3), cols["o1_kart"], m_chip, bevel=0.2)
    add_box("eMMC_32GB", (11.5, 13.0, 1.2), (40.5, 42.0, 7.2), cols["o1_kart"], m_chip, bevel=0.2)
    add_box("WiFi_RF_Kalkan", (16.0, 14.0, 2.4), (22.0, 55.0, 7.8), cols["o1_kart"], m_steel, bevel=0.3)
    # 40-pin GPIO header (kapaktaki üst yarıkla hizalı)
    add_box("GPIO_Taban", (51.0, 5.2, 2.6), (38.5, 83.0, 7.9), cols["o1_kart"], m_fan)
    for p in range(20):
        px = 14.3 + p * 2.54
        for dy in (-1.27, 1.27):
            add_box(f"GPIO_Pin_{p}_{dy}", (0.65, 0.65, 9.0), (px, 83.0 + dy, 13.5), cols["o1_kart"], m_gold)
    # MIPI CSI-2 konnektör (kapaktaki CSI yarığıyla hizalı)
    add_box("MIPI_CSI_Soket", (6.0, 22.0, 5.6), (68.0, 21.0, 9.4), cols["o1_kart"], m_white, bevel=0.2)
    add_box("MIPI_CSI_Mandal", (2.2, 22.4, 2.0), (68.0, 21.0, 12.2), cols["o1_kart"], m_fan)
    # Kenar portları: RJ45 Ethernet, 2× USB-A, HDMI, USB-C
    add_box("Port_Ethernet", (16.5, 21.0, 13.5), (14.0, 19.0, 13.4), cols["o1_kart"], m_steel, bevel=0.4)
    add_box("Port_USB3_A", (14.5, 17.5, 15.0), (14.0, 42.0, 14.1), cols["o1_kart"], m_steel, bevel=0.3)
    add_box("Port_USB3_Dil", (2.0, 13.0, 2.2), (6.8, 42.0, 17.0), cols["o1_kart"], m_blue)
    add_box("Port_HDMI", (11.5, 15.0, 6.2), (35.0, 12.5, 9.7), cols["o1_kart"], m_steel, bevel=0.3)
    add_box("Port_USBC", (9.2, 8.0, 3.4), (52.0, 10.5, 8.3), cols["o1_kart"], m_steel, bevel=0.4)

    # 3. T3 GEMSTONE O1 AKTİF SOĞUTUCU (Alüminyum Kanatlı Heatsink + 35 mm PWM Fan)
    # Kapaktaki dairesel fan açıklığı (X=64, Y=58) ile tam eş merkezli!
    hs_cx, hs_cy = 64.0, 58.0
    add_box("Sogutucu_Taban", (44.0, 44.0, 3.4), (hs_cx, hs_cy, 10.3), cols["sogutucu"], m_alu, bevel=0.4)
    # 11 alüminyum soğutma kanadı (fan etrafında dairesel cep bırakarak)
    for fi in range(11):
        fy = hs_cy - 20.0 + fi * 4.0
        dy = abs(fy - hs_cy)
        if dy > 17.6:
            add_box(f"Kanat_{fi}", (44.0, 1.5, 15.0), (hs_cx, fy, 19.5), cols["sogutucu"], m_alu, bevel=0.15)
        else:
            half_chord = math.sqrt(max(0.0, 18.2 ** 2 - dy ** 2))
            seg_w = max(2.2, 22.0 - half_chord)
            add_box(f"Kanat_L_{fi}", (seg_w, 1.5, 15.0), (hs_cx - 22.0 + seg_w / 2.0, fy, 19.5), cols["sogutucu"], m_alu, bevel=0.15)
            add_box(f"Kanat_R_{fi}", (seg_w, 1.5, 15.0), (hs_cx + 22.0 - seg_w / 2.0, fy, 19.5), cols["sogutucu"], m_alu, bevel=0.15)
    # 35 mm PWM Fan: dış halka + göbek + 7 eğimli kanat
    add_tube("Fan_Halka", 17.5, 15.6, 10.0, (hs_cx, hs_cy, 22.5), cols["sogutucu"], m_fan, segs=36)
    add_cyl("Fan_Gobek", 5.8, 9.0, (hs_cx, hs_cy, 22.5), cols["sogutucu"], m_fan, verts=24)
    add_cyl("Fan_Etiket", 4.6, 0.3, (hs_cx, hs_cy, 27.1), cols["sogutucu"], m_alu, verts=24)
    for bi in range(7):
        ang = 2.0 * math.pi * bi / 7.0
        bx = hs_cx + math.cos(ang) * 10.2
        by = hs_cy + math.sin(ang) * 10.2
        add_box(f"Fan_Kanat_{bi}", (9.8, 4.2, 1.1), (bx, by, 22.5), cols["sogutucu"], m_fan,
                rot=(0.45, 0.0, ang), bevel=0.15)

    # 4. YENİ 3B BASILABİLİR KAMERA KOLU + PI CAM 3 YUVASI + 12 MM BUZZER YUVASI
    # Mevcut kapağın alt iki M3 vidasına (3.8, 3.8) ve (105.2, 3.8) birebir oturur!
    z_lid = 35.4
    # Alt çapraz ray (kapağın alt kenarına oturur, Wasteye yazısını kapatmaz)
    add_box("Kol_Alt_Ray", (109.0, 9.2, 5.2), (54.5, 4.6, z_lid + 2.6), cols["kol_buzzer_baski"], m_arm, bevel=0.6)
    # Sol ve sağ dikey tutucu kulaklar (Wasteye yazısını hiç kapatmadan yan kenarları sarar)
    add_box("Kol_Sol_Kulak", (8.2, 42.0, 5.2), (4.1, 21.0, z_lid + 2.6), cols["kol_buzzer_baski"], m_arm, bevel=0.6)
    add_box("Kol_Sag_Kulak", (8.2, 28.0, 5.2), (104.9, 14.0, z_lid + 2.6), cols["kol_buzzer_baski"], m_arm, bevel=0.6)
    # İki ön köşe M3 vida halkası
    for idx, (vx, vy) in enumerate([(3.8, 3.8), (105.2, 3.8)]):
        add_tube(f"Kol_Vida_Yuvasi_{idx}", 4.2, 1.7, 5.6, (vx, vy, z_lid + 2.8), cols["kol_buzzer_baski"], m_arm, segs=24)
        add_cyl(f"Kol_M3_Vida_{idx}", 2.8, 1.6, (vx, vy, z_lid + 6.0), cols["kol_buzzer_baski"], m_steel, verts=20)

    # Entegre 12 mm Piezo Buzzer Yuvası (sol kulak üst ucunda: Wasteye yazısı %100 açık, GPIO yarığına en kısa kablo yolu!)
    bz_x, bz_y, bz_z = 4.1, 41.5, z_lid + 5.6
    add_cyl("Buzzer_Yuva_Taban", 8.4, 2.2, (bz_x, bz_y, z_lid + 1.1), cols["kol_buzzer_baski"], m_arm, verts=32)
    add_tube("Buzzer_Yuva_Duvar", 8.4, 6.25, 10.6, (bz_x, bz_y, bz_z + 1.2), cols["kol_buzzer_baski"], m_arm, segs=36)

    # Alt mafsal (tilt eklemi + tırtıllı sıkma topuzu)
    p1 = Vector((54.5, 6.0, z_lid + 9.5))
    add_box("Mafsal1_Taban", (20.0, 10.0, 9.5), (54.5, 5.5, z_lid + 5.0), cols["kol_buzzer_baski"], m_arm, bevel=0.6)
    add_cyl("Mafsal1_Mil", 6.2, 22.0, p1, cols["kol_buzzer_baski"], m_arm, rot=(0, math.pi / 2, 0), verts=28)
    add_knurled_knob("Mafsal1_Topuz", 8.2, 7.0, (p1.x - 13.5, p1.y, p1.z), cols["kol_buzzer_baski"], m_arm,
                     rot=(0, math.pi / 2, 0))

    # Uzatma kamera kolu (duvar montajında tepsi üzerine ileriye doğru uzanan rijit kol)
    p2 = Vector((54.5, 36.0, z_lid + 106.0))
    arm_vec = p2 - p1
    arm_len = arm_vec.length
    arm_mid = (p1 + p2) * 0.5
    pitch = math.atan2(arm_vec.y, arm_vec.z)
    add_box("Kamera_Kolu_Govde", (13.0, 11.0, arm_len), arm_mid, cols["kol_buzzer_baski"], m_arm,
            rot=(-pitch, 0.0, 0.0), bevel=1.0)
    # Kol yan güçlendirme nervürleri
    add_box("Kamera_Kolu_Nervur_L", (2.2, 5.0, arm_len * 0.78), arm_mid + Vector((-6.8, 0, 0)),
            cols["kol_buzzer_baski"], m_arm, rot=(-pitch, 0.0, 0.0), bevel=0.3)
    add_box("Kamera_Kolu_Nervur_R", (2.2, 5.0, arm_len * 0.78), arm_mid + Vector((6.8, 0, 0)),
            cols["kol_buzzer_baski"], m_arm, rot=(-pitch, 0.0, 0.0), bevel=0.3)

    # Üst kamera mafsalı + tırtıllı ayar topuzu
    add_cyl("Mafsal2_Mil", 5.8, 22.0, p2, cols["kol_buzzer_baski"], m_arm, rot=(0, math.pi / 2, 0), verts=28)
    add_knurled_knob("Mafsal2_Topuz", 7.8, 6.8, (p2.x + 13.5, p2.y, p2.z), cols["kol_buzzer_baski"], m_arm,
                     rot=(0, math.pi / 2, 0))

    # Raspberry Pi Camera Module 3 Yuvası (25x24 mm kartı tutar, lens -Y yani AŞAĞI bakar!)
    cam_c = Vector((54.5, 35.0, z_lid + 123.5))
    add_box("Cam_Kafa_Boyun", (16.0, 10.0, 14.0), (54.5, 35.5, z_lid + 111.5), cols["kol_buzzer_baski"], m_arm, bevel=0.6)
    # Üst plaka + 4 yan duvar (kamera kartı içeride korunur, alt -Y lens açıklığı açık)
    add_box("Cam_Yuva_Ust", (31.0, 4.2, 29.5), (cam_c.x, cam_c.y + 4.8, cam_c.z), cols["kol_buzzer_baski"], m_arm, bevel=0.6)
    add_box("Cam_Yuva_Yan_L", (3.0, 10.5, 29.5), (cam_c.x - 14.0, cam_c.y + 0.8, cam_c.z), cols["kol_buzzer_baski"], m_arm, bevel=0.5)
    add_box("Cam_Yuva_Yan_R", (3.0, 10.5, 29.5), (cam_c.x + 14.0, cam_c.y + 0.8, cam_c.z), cols["kol_buzzer_baski"], m_arm, bevel=0.5)
    add_box("Cam_Yuva_On", (31.0, 10.5, 3.0), (cam_c.x, cam_c.y + 0.8, cam_c.z + 13.3), cols["kol_buzzer_baski"], m_arm, bevel=0.5)
    # Arka duvarda CSI şerit kablo geçiş açıklığı bırakılmış yan destekler
    add_box("Cam_Yuva_Arka_L", (6.5, 10.5, 3.0), (cam_c.x - 12.2, cam_c.y + 0.8, cam_c.z - 13.3), cols["kol_buzzer_baski"], m_arm, bevel=0.4)
    add_box("Cam_Yuva_Arka_R", (6.5, 10.5, 3.0), (cam_c.x + 12.2, cam_c.y + 0.8, cam_c.z - 13.3), cols["kol_buzzer_baski"], m_arm, bevel=0.4)

    # 5. 12 MM PIEZO BUZZER MODÜLÜ (yuvasının içinde)
    add_cyl("Buzzer_Govde", 6.0, 9.5, (bz_x, bz_y, bz_z + 1.4), cols["buzzer_modul"], m_buzzer, verts=32)
    add_tube("Buzzer_Ses_Halkasi", 5.2, 1.5, 0.6, (bz_x, bz_y, bz_z + 6.3), cols["buzzer_modul"], m_buzzer, segs=28)
    add_cyl("Buzzer_Pirinç_Diyafram", 1.4, 0.4, (bz_x, bz_y, bz_z + 5.9), cols["buzzer_modul"], m_gold, verts=16)

    # 6. RASPBERRY PI CAMERA MODULE 3 (IMX708) — Lens AŞAĞI (-Y) bakar
    add_box("PiCam3_PCB", (25.0, 1.4, 24.0), (cam_c.x, cam_c.y + 1.6, cam_c.z), cols["picam_modul"], m_picam_pcb, bevel=0.2)
    # 4× M2 montaj halkası (21.0 x 12.5 mm)
    for idx, (dx, dz) in enumerate([(-10.5, -6.25), (10.5, -6.25), (-10.5, 6.25), (10.5, 6.25)]):
        add_tube(f"PiCam3_M2_{idx}", 1.8, 1.0, 1.6, (cam_c.x + dx, cam_c.y + 1.6, cam_c.z + dz),
                 cols["picam_modul"], m_gold, rot=(math.pi / 2, 0, 0), segs=16)
    # IMX708 Otofokus VCM Lens Modülü (12 × 12 × 11.2 mm, -Y yönüne uzanır)
    add_box("PiCam3_VCM_Kutu", (12.0, 10.0, 12.0), (cam_c.x, cam_c.y - 4.0, cam_c.z + 1.0),
            cols["picam_modul"], m_chip, bevel=0.4)
    add_cyl("PiCam3_Lens_Halka", 4.6, 2.2, (cam_c.x, cam_c.y - 9.6, cam_c.z + 1.0),
            cols["picam_modul"], m_fan, rot=(math.pi / 2, 0, 0), verts=28)
    add_cyl("PiCam3_Lens_Cam", 3.1, 0.8, (cam_c.x, cam_c.y - 10.6, cam_c.z + 1.0),
            cols["picam_modul"], m_lens, rot=(math.pi / 2, 0, 0), verts=28)
    # Arka CSI konnektörü
    add_box("PiCam3_CSI_Soket", (17.0, 3.0, 4.2), (cam_c.x, cam_c.y - 0.5, cam_c.z - 9.5),
            cols["picam_modul"], m_white, bevel=0.2)

    # 7. MIPI CSI-2 ŞERİT KABLO + BUZZER GPIO KABLOLARI
    ribbon_pts = [
        (68.0, 21.0, 31.0),
        (68.0, 22.5, 42.0),
        (63.0, 32.0, 66.0),
        (56.5, 40.5, 92.0),
        (54.5, 40.5, 118.0),
        (54.5, 36.5, 138.0),
        (54.5, 34.5, z_lid + 114.0),
    ]
    add_ribbon_curve("MIPI_CSI2_Kablo", ribbon_pts, width=15.5, thickness=0.45, col=cols["kablolar"], mat=m_ribbon)

    # Buzzer'dan kapağın GPIO yarığına (Y=83) giden çift GPIO kablosu
    w1_pts = [(bz_x - 1.5, bz_y + 7.2, bz_z + 1.0), (5.5, 58.0, z_lid + 6.5), (12.0, 74.0, z_lid + 5.0), (19.0, 82.8, z_lid - 2.0)]
    w2_pts = [(bz_x + 2.0, bz_y + 7.2, bz_z + 1.0), (9.0, 58.0, z_lid + 6.5), (15.5, 74.0, z_lid + 5.0), (22.5, 82.8, z_lid - 2.0)]
    add_wire("Buzzer_Kablo_GND", w1_pts, 0.75, cols["kablolar"], m_fan)
    add_wire("Buzzer_Kablo_GPIO", w2_pts, 0.75, cols["kablolar"], m_red)

    return cols


def setup_studio_and_render(cols, render_dir: Path):
    render_dir.mkdir(parents=True, exist_ok=True)
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE"
    scene.render.resolution_x = 1600
    scene.render.resolution_y = 1200
    scene.render.film_transparent = False
    scene.view_settings.view_transform = "AgX"
    try:
        scene.view_settings.look = "AgX - Medium High Contrast"
    except Exception:
        pass

    # Koyu teknik stüdyo arka planı (yüksek kontrastlı editoryal karanlık stüdyo)
    world = bpy.data.worlds.new("StudioWorld")
    scene.world = world
    bg = world.node_tree.nodes.get("Background")
    bg.inputs["Color"].default_value = (0.032, 0.042, 0.054, 1.0)
    bg.inputs["Strength"].default_value = 0.85

    # Tüm parçaları gerçek duvar montajı açısına döndürmek için kök Empty
    root = bpy.data.objects.new("Montaj_Koku", None)
    scene.collection.objects.link(root)
    for cname, col in cols.items():
        grp = bpy.data.objects.new(f"Katman_{cname}", None)
        scene.collection.objects.link(grp)
        grp.parent = root
        for obj in col.objects:
            obj.parent = grp

    # X ekseni etrafında +90 derece döndür: (x, y, z) -> (x, -z, y)
    root.rotation_euler = Euler((math.pi / 2.0, 0.0, 0.0), "XYZ")
    root.location = (-54.5, 45.0, 0.0)

    # Güçlü yönlü + 4 noktalı stüdyo aydınlatması (mm ölçeği için kalibre edilmiş)
    def add_sun(name, rot_deg, energy, color=(1, 1, 1)):
        ld = bpy.data.lights.new(name, type="SUN")
        ld.energy = energy
        ld.color = color
        ld.angle = math.radians(12.0)
        lo = bpy.data.objects.new(name, ld)
        lo.rotation_euler = Euler([math.radians(a) for a in rot_deg], "XYZ")
        scene.collection.objects.link(lo)
        return lo

    def add_area_light(name, loc, target, energy, size, color=(1, 1, 1)):
        ld = bpy.data.lights.new(name, type="AREA")
        ld.energy = energy
        ld.size = size
        ld.color = color
        lo = bpy.data.objects.new(name, ld)
        lo.location = loc
        direction = Vector(target) - Vector(loc)
        lo.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
        scene.collection.objects.link(lo)
        return lo

    add_sun("KeySun", (52, -18, 38), 2.8, (1.0, 0.98, 0.95))
    add_sun("FillSun", (28, 35, -125), 1.1, (0.75, 0.88, 1.0))
    add_sun("RimSun", (68, 12, 165), 2.4, (0.48, 0.96, 0.88))
    add_area_light("FrontBounce", (95, -260, 45), (0, -35, 45), 420000, 240, (1.0, 0.97, 0.92))
    add_area_light("UnderFill", (30, -180, -110), (0, -60, 25), 350000, 220, (0.95, 0.88, 0.80))

    cam_data = bpy.data.cameras.new("Kamera")
    cam_data.lens = 46.0
    cam_data.clip_start = 1.0
    cam_data.clip_end = 5000.0
    cam = bpy.data.objects.new("Kamera", cam_data)
    scene.collection.objects.link(cam)
    scene.camera = cam

    def aim_cam(loc, target, lens=46.0):
        cam_data.lens = lens
        cam.location = Vector(loc)
        direction = Vector(target) - Vector(loc)
        cam.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()

    # RENDER 1: TAM MONTAJ HERO GÖRÜNÜMÜ (hem göz ızgarasını hem soğutucuyu hem buzzer+Pi Cam lensini gösterir)
    aim_cam((-162, -225, 76), (4, -36, 44), lens=44.0)
    scene.render.filepath = str(render_dir / "montaj_tam.png")
    bpy.ops.render.render(write_still=True)

    # RENDER 2: PATLATILMIŞ MÜHENDİSLİK MONTAJ GÖRÜNÜMÜ (6 katmanın tamamı net ayrık)
    offsets = {
        "Katman_taban": (0.0, 0.0, -76.0),
        "Katman_o1_kart": (0.0, 0.0, -24.0),
        "Katman_sogutucu": (0.0, 0.0, 22.0),
        "Katman_kapak": (0.0, 0.0, 62.0),
        "Katman_kol_buzzer_baski": (0.0, 0.0, 108.0),
        "Katman_buzzer_modul": (-18.0, 12.0, 134.0),
        "Katman_picam_modul": (0.0, -28.0, 108.0),
        "Katman_kablolar": (0.0, 0.0, 108.0),
    }
    for gname, off in offsets.items():
        bpy.data.objects[gname].location = off

    aim_cam((315, -345, 165), (4, -76, 46), lens=44.0)
    scene.render.filepath = str(render_dir / "montaj_patlatilmis.png")
    bpy.ops.render.render(write_still=True)


def main():
    args = parse_args()
    out_dir = args.cikti.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    clear_scene()
    cols = build_assembly(out_dir)

    # 1. Yalnızca 3B basılabilir yeni parça: Kamera Kolu + Pi Cam 3 Yuvası + 12 mm Buzzer Yuvası
    export_collection_stl([cols["kol_buzzer_baski"]], out_dir / "Wasteye_kamera_kolu_ve_buzzer.stl", decimate_heavy=False)

    # 2. Tam montaj 3D modeli (GitHub 3D görüntüleyici için optimize, <4 MB)
    export_collection_stl(
        [cols["taban"], cols["o1_kart"], cols["sogutucu"], cols["kapak"],
         cols["kol_buzzer_baski"], cols["buzzer_modul"], cols["picam_modul"], cols["kablolar"]],
        out_dir / "Wasteye_tam_duzenek.stl",
        decimate_heavy=True,
    )

    if args.render_dizini:
        setup_studio_and_render(cols, args.render_dizini.resolve())

    print("WASTEYE_3D_OK")


if __name__ == "__main__":
    main()
