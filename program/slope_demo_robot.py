#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
slope_demo_robot.py -- node demo: hitung sudut (program SAMA seperti slope_node_robot.py)
+ visualisasi untuk RViz. Hanya VISION. Tidak menyentuh servo/gerak robot.

Menggantikan slope_node_robot.py saat demo (JANGAN jalankan keduanya bersamaan,
nama node sama). Topic lama tetap ada: /slope/angle, /slope/angle_frame, /slope/info.
Topic baru (semua di bawah /slope/viz dan /slope/status):
  /slope/viz/points   PointCloud2  awan titik 3D (abu/warna tinggi), ROI: hijau=inlier RANSAC, merah=outlier
  /slope/viz/markers  MarkerArray  bidang RANSAC, panah normal, busur sudut, teks sudut
  /slope/viz/image    Image        depth berwarna + kotak ROI + inlier hijau
  /slope/status       String       ringkasan 1 baris
Frame RViz: "slope_view" (X depan, Y kiri, Z atas), sudah dikoreksi offset kalibrasi
sehingga lantai tampak datar. Tinggi kamera (--tinggi) hanya untuk tampilan.
Pakai:
  python slope_demo_robot.py --offset-file hasil/offset_robot_akhir.txt
"""
from __future__ import print_function, division
import argparse, math, os, sys, time
import numpy as np

AKAR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AKAR)
import slope_node_robot as sn
import slope_core

FRAME = "slope_view"


# ------------------------------------------------------------------ geometri
def ke_view(P):
    """kamera optik (x kanan, y bawah, z depan) -> view (X depan, Y kiri, Z atas)"""
    return np.stack([P[:, 2], -P[:, 0], -P[:, 1]], axis=1)


def rot_y(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def titik_roi(depth, roi):
    """sama dengan sn.titik_3d, tapi juga mengembalikan indeks piksel"""
    r0, r1, c0, c1 = roi
    sub = depth[r0:r1, c0:c1].astype(np.float64)
    v, u = np.mgrid[r0:r1, c0:c1]
    Z = sub / 1000.0
    ok = (Z > sn.Z_MIN) & (Z < sn.Z_MAX)
    X = (u - sn.CX) * Z / sn.F
    Y = (v - sn.CY) * Z / sn.F
    return np.stack([X[ok], Y[ok], Z[ok]], axis=1), v[ok], u[ok]


def awan_adegan(depth, stride, roi=None):
    d = depth[::stride, ::stride].astype(np.float64)
    v, u = np.mgrid[0:depth.shape[0]:stride, 0:depth.shape[1]:stride]
    Z = d / 1000.0
    ok = (Z > sn.Z_MIN) & (Z < sn.Z_MAX)
    if roi is not None:                      # piksel ROI digambar terpisah (hijau/merah)
        r0, r1, c0, c1 = roi
        ok &= ~((v >= r0) & (v < r1) & (u >= c0) & (u < c1))
    X = (u - sn.CX) * Z / sn.F
    Y = (v - sn.CY) * Z / sn.F
    return np.stack([X[ok], Y[ok], Z[ok]], axis=1)


def jet(t):
    """t 0..1 -> RGB uint8 (N,3), tanpa matplotlib"""
    t = np.clip(t, 0, 1)
    r = np.clip(1.5 - np.abs(4 * t - 3), 0, 1)
    g = np.clip(1.5 - np.abs(4 * t - 2), 0, 1)
    b = np.clip(1.5 - np.abs(4 * t - 1), 0, 1)
    return (np.stack([r, g, b], axis=-1) * 255).astype(np.uint8)


def quat_dari_matriks(R):
    t = R[0, 0] + R[1, 1] + R[2, 2]
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        return ((R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s, 0.25 * s)
    i = int(np.argmax([R[0, 0], R[1, 1], R[2, 2]]))
    j, k = (i + 1) % 3, (i + 2) % 3
    s = math.sqrt(R[i, i] - R[j, j] - R[k, k] + 1.0) * 2
    q = [0, 0, 0, 0]
    q[i] = 0.25 * s
    q[j] = (R[j, i] + R[i, j]) / s
    q[k] = (R[k, i] + R[i, k]) / s
    q[3] = (R[k, j] - R[j, k]) / s
    return tuple(q)


def analisa(depth, rng, offset, tinggi, stride, penuh=False, awan=True):
    """Hitung semuanya. Kembalikan dict atau None. Murni numpy (bisa diuji tanpa ROS)."""
    t0 = time.time()
    roi = slope_core.cari_roi(depth)
    if roi is None:
        return None
    r0, r1, c0, c1 = roi
    if (r1 - r0) < 20 or (c1 - c0) < 10 or r0 < 0 or r1 > depth.shape[0]:
        return None                              # ROI tidak valid (kamera tidak melihat bidang)
    P, rr, cc = titik_roi(depth, roi)
    if len(P) < 500:
        return None
    hasil = sn.ransac_bidang(P, rng, penuh)
    if hasil is None:
        return None
    n, d, inl = hasil
    mentah = sn.sudut_dari_normal(n)
    koreksi = mentah - offset
    cm = (time.time() - t0) * 1000.0

    R = rot_y(math.radians(offset))          # ratakan lantai (kalibrasi)
    def view(Pc):
        Pv = ke_view(Pc).dot(R.T)
        Pv[:, 2] += tinggi
        return Pv
    Pv = view(P)
    Pin = Pv[inl]
    nv = R.dot(np.array([n[2], -n[0], -n[1]]))   # normal dalam view: (z,-x,-y), lalu diratakan
    if nv[2] < 0:
        nv = -nv
    elev = math.degrees(math.atan2(-nv[0], nv[2]))   # sudut bidang terhadap datar di tampilan

    c = Pin.mean(axis=0)
    ex = np.array([1.0, 0, 0])
    u = ex - ex.dot(nv) * nv
    u /= np.linalg.norm(u)
    v = np.cross(nv, u)
    a = (Pin - c).dot(u); b = (Pin - c).dot(v)
    amin, amax, bmin, bmax = a.min(), a.max(), b.min(), b.max()
    pusat = c + u * (amin + amax) / 2 + v * (bmin + bmax) / 2
    pivot = c + u * amin + v * (bmin + bmax) / 2
    out = {"roi": roi, "mentah": mentah, "koreksi": koreksi, "inlier": 100.0 * inl.sum() / len(P),
           "n": len(P), "cm": cm, "elev": elev, "normal": nv, "u": u, "v": v,
           "pusat": pusat, "ukuran": (amax - amin, bmax - bmin), "pivot": pivot,
           "rr": rr, "cc": cc, "inl": inl}
    if awan:
        S = view(awan_adegan(depth, stride, roi))
        tt = (S[:, 2] + 0.1) / 1.0                 # warna menurut tinggi (0..1 m)
        cs = jet(0.15 + 0.5 * np.clip(tt, 0, 1))
        cs = (cs.astype(np.float64) * 0.45 + 90).astype(np.uint8)   # redupkan agar ROI menonjol
        cin = np.tile(np.array([[30, 255, 60]], np.uint8), (len(Pin), 1))
        cout = np.tile(np.array([[255, 60, 40]], np.uint8), (int((~inl).sum()), 1))
        out["cloud_xyz"] = np.vstack([S, Pin, Pv[~inl]]).astype(np.float32)
        out["cloud_rgb"] = np.vstack([cs, cin, cout])
    return out


def pak_rgb(rgb):
    r, g, b = rgb[:, 0].astype(np.uint32), rgb[:, 1].astype(np.uint32), rgb[:, 2].astype(np.uint32)
    return ((r << 16) | (g << 8) | b).view(np.float32)


def gambar_depth(depth, h, cv2=None):
    d = depth.astype(np.float64) / 1000.0
    ok = (d > sn.Z_MIN) & (d < 2.5)
    img = np.zeros(depth.shape + (3,), np.uint8)
    img[ok] = jet((d[ok] - 0.3) / 2.2)
    if h is not None:
        m = np.zeros(depth.shape, bool)
        m[h["rr"][h["inl"]], h["cc"][h["inl"]]] = True
        img[m] = (img[m] * 0.4 + np.array([30, 255, 60]) * 0.6).astype(np.uint8)
        r0, r1, c0, c1 = h["roi"]
        for t in (0, 1):
            img[r0:r1, max(c0 - t, 0)] = 255; img[r0:r1, min(c1 - 1 + t, img.shape[1] - 1)] = 255
            img[max(r0 - t, 0), c0:c1] = 255; img[min(r1 - 1 + t, img.shape[0] - 1), c0:c1] = 255
    img[:34] = (img[:34] * 0.25).astype(np.uint8)
    if cv2 is not None:
        try:
            if h is None:
                cv2.putText(img, "ROI TIDAK VALID", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 80, 80), 2)
            else:
                cv2.putText(img, "Sudut %.1f deg | inlier %.0f%% | ROI hijau=bidang" % (h["koreksi"], h["inlier"]),
                            (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        except Exception:
            pass
    return np.ascontiguousarray(img)


# ------------------------------------------------------------------ ROS
def mode_ros(args):
    import rospy
    from sensor_msgs.msg import Image, PointCloud2, PointField
    from std_msgs.msg import Float32, Float32MultiArray, String
    from visualization_msgs.msg import Marker, MarkerArray
    from geometry_msgs.msg import Point
    try:
        import cv2
    except Exception:
        cv2 = None

    rospy.init_node("slope_estimator", anonymous=False)
    offset = sn.baca_offset(args.offset_file)
    if offset is None:
        rospy.logwarn("offset belum ada -> 0. Sudut tidak dikoreksi!"); offset = 0.0
    rospy.loginfo("offset = %+.4f deg | cv2 %s" % (offset, "ada" if cv2 else "tidak ada (teks di gambar dimatikan)"))

    pa = rospy.Publisher("/slope/angle", Float32, queue_size=1)
    pf = rospy.Publisher("/slope/angle_frame", Float32, queue_size=1)
    pi = rospy.Publisher("/slope/info", Float32MultiArray, queue_size=1)
    pp = rospy.Publisher("/slope/viz/points", PointCloud2, queue_size=1)
    pm = rospy.Publisher("/slope/viz/markers", MarkerArray, queue_size=1)
    pg = rospy.Publisher("/slope/viz/image", Image, queue_size=1)
    ps = rospy.Publisher("/slope/status", String, queue_size=1)
    try:  # frame sendiri, terpisah dari TF robot
        import tf2_ros
        from geometry_msgs.msg import TransformStamped
        sb = tf2_ros.StaticTransformBroadcaster()
        ts = TransformStamped()
        ts.header.stamp = rospy.Time.now(); ts.header.frame_id = "slope_world"; ts.child_frame_id = FRAME
        ts.transform.rotation.w = 1.0
        sb.sendTransform(ts)
    except Exception as e:
        rospy.logwarn("TF statis tidak dibuat (%s). Di RViz ketik Fixed Frame: %s" % (e, FRAME))

    csvf = None
    if args.csv:
        if os.path.exists(args.csv):
            sys.exit("[ERROR] %s sudah ada (tidak ditimpa)." % args.csv)
        csvf = open(args.csv, "w")
        csvf.write("waktu_s,sudut_deg,sudut_frame_deg,mentah_deg,inlier_pct,n_titik,hitung_ms\n")

    st = {"last": 0.0, "hist": [], "t_log": time.time(), "n": 0, "t0": time.time()}
    rng = np.random.RandomState(args.seed)
    periode = 1.0 / args.rate

    def marker(i, tipe, ns="slope"):
        m = Marker()
        m.header.frame_id = FRAME; m.header.stamp = rospy.Time.now()
        m.ns = ns; m.id = i; m.type = tipe; m.action = Marker.ADD
        m.pose.orientation.w = 1.0
        m.lifetime = rospy.Duration(1.0)
        return m

    def warna(m, r, g, b, a=1.0):
        m.color.r, m.color.g, m.color.b, m.color.a = r, g, b, a

    def titik(p):
        return Point(float(p[0]), float(p[1]), float(p[2]))

    def penanda(h):
        arr = MarkerArray()
        hapus = Marker(); hapus.action = Marker.DELETEALL; hapus.header.frame_id = FRAME
        arr.markers.append(hapus)
        if h is None:
            t = marker(0, Marker.TEXT_VIEW_FACING)
            t.pose.position.x, t.pose.position.z = 1.0, 0.8
            t.scale.z = 0.12; warna(t, 1.0, 0.3, 0.3); t.text = "ROI TIDAK VALID"
            arr.markers.append(t); return arr
        nv, u, pv = h["normal"], h["u"], h["pivot"]
        # kamera
        k = marker(1, Marker.CUBE); k.pose.position.z = args.tinggi
        k.scale.x, k.scale.y, k.scale.z = 0.06, 0.12, 0.04; warna(k, 0.9, 0.9, 0.9)
        arr.markers.append(k)
        tk = marker(2, Marker.TEXT_VIEW_FACING); tk.pose.position.z = args.tinggi + 0.07
        tk.scale.z = 0.05; warna(tk, 1, 1, 1); tk.text = "kamera"; arr.markers.append(tk)
        # bidang RANSAC
        b = marker(3, Marker.CUBE)
        R = np.stack([u, h["v"], nv], axis=1)
        q = quat_dari_matriks(R)
        b.pose.position.x, b.pose.position.y, b.pose.position.z = [float(x) for x in h["pusat"]]
        b.pose.orientation.x, b.pose.orientation.y, b.pose.orientation.z, b.pose.orientation.w = q
        b.scale.x, b.scale.y, b.scale.z = max(h["ukuran"][0], 0.02), max(h["ukuran"][1], 0.02), 0.006
        if h["inlier"] >= 90: warna(b, 0.15, 0.9, 0.35, 0.55)
        else: warna(b, 1.0, 0.8, 0.1, 0.55)
        arr.markers.append(b)
        # panah normal
        a = marker(4, Marker.ARROW)
        a.points = [titik(h["pusat"]), titik(h["pusat"] + nv * 0.25)]
        a.scale.x, a.scale.y, a.scale.z = 0.012, 0.03, 0.05; warna(a, 0.2, 0.6, 1.0)
        arr.markers.append(a)
        # garis datar acuan + garis bidang + busur sudut
        r = 0.30
        l1 = marker(5, Marker.LINE_STRIP); l1.scale.x = 0.012; warna(l1, 1, 1, 1)
        l1.points = [titik(pv), titik(pv + np.array([0.55, 0, 0]))]; arr.markers.append(l1)
        l2 = marker(6, Marker.LINE_STRIP); l2.scale.x = 0.012; warna(l2, 1.0, 0.85, 0.1)
        l2.points = [titik(pv), titik(pv + u * 0.55)]; arr.markers.append(l2)
        th = math.radians(h["elev"])
        ar = marker(7, Marker.LINE_STRIP); ar.scale.x = 0.01; warna(ar, 1.0, 0.5, 0.1)
        for s in np.linspace(0, th, 24):
            ar.points.append(titik(pv + r * np.array([math.cos(s), 0, math.sin(s)])))
        arr.markers.append(ar)
        tl = marker(8, Marker.TEXT_VIEW_FACING)
        mid = th / 2
        tl.pose.position.x, tl.pose.position.y, tl.pose.position.z = [float(x) for x in pv + 1.35 * r * np.array([math.cos(mid), 0, math.sin(mid)])]
        tl.scale.z = 0.07; warna(tl, 1.0, 0.7, 0.2); tl.text = "%.1f deg" % h["koreksi"]
        arr.markers.append(tl)
        # teks besar
        tb = marker(9, Marker.TEXT_VIEW_FACING)
        tb.pose.position.x, tb.pose.position.y, tb.pose.position.z = [float(x) for x in pv + np.array([0.1, 0, 0.75])]
        tb.scale.z = 0.12; warna(tb, 1, 1, 1)
        tb.text = "Sudut kemiringan: %.1f deg\ninlier RANSAC %.0f%%" % (h["koreksi"], h["inlier"])
        arr.markers.append(tb)
        return arr

    def kirim_awan(h):
        xyz, rgb = h["cloud_xyz"], h["cloud_rgb"]
        a = np.zeros(len(xyz), dtype=[("x", "f4"), ("y", "f4"), ("z", "f4"), ("rgb", "f4")])
        a["x"], a["y"], a["z"], a["rgb"] = xyz[:, 0], xyz[:, 1], xyz[:, 2], pak_rgb(rgb)
        m = PointCloud2()
        m.header.frame_id = FRAME; m.header.stamp = rospy.Time.now()
        m.height, m.width = 1, len(a)
        m.fields = [PointField(name=nm, offset=o, datatype=PointField.FLOAT32, count=1)
                    for nm, o in (("x", 0), ("y", 4), ("z", 8), ("rgb", 12))]
        m.is_bigendian = False; m.point_step = 16; m.row_step = 16 * len(a); m.is_dense = True
        m.data = a.tobytes() if hasattr(a, "tobytes") else a.tostring()
        pp.publish(m)

    def cb(msg):
        now = time.time()
        if now - st["last"] < periode:
            return
        st["last"] = now
        try:
            depth = sn.ambil_depth(msg)
        except Exception as e:
            rospy.logerr(str(e)); return
        try:
            h = analisa(depth, rng, offset, args.tinggi, args.stride, args.penuh, not args.tanpa_awan)
        except Exception as e:                   # jangan sampai node mati karena 1 frame jelek
            rospy.logwarn_throttle(2, "frame dilewati: %s" % e)
            h = None
        stamp = msg.header.stamp.to_sec() if msg.header.stamp.to_sec() > 0 else None
        lat = (rospy.Time.now().to_sec() - stamp) * 1000.0 if stamp else float("nan")
        pm.publish(penanda(h))
        im = gambar_depth(depth, h, cv2)
        g = Image(); g.header.frame_id = FRAME; g.header.stamp = rospy.Time.now()
        g.height, g.width, g.encoding, g.step = im.shape[0], im.shape[1], "rgb8", im.shape[1] * 3
        g.data = im.tobytes() if hasattr(im, "tobytes") else im.tostring()
        pg.publish(g)
        if h is None:
            pi.publish(Float32MultiArray(data=[float("nan")] * 7 + [0.0]))
            ps.publish(String(data="ROI tidak valid"))
            rospy.logwarn_throttle(2, "frame gagal (ROI/titik tidak cukup)")
            return
        if not args.tanpa_awan:
            kirim_awan(h)
        st["hist"].append(h["koreksi"]); st["hist"] = st["hist"][-args.jendela:]
        filt = float(np.mean(st["hist"]))
        pa.publish(Float32(data=filt)); pf.publish(Float32(data=h["koreksi"]))
        pi.publish(Float32MultiArray(data=[filt, h["koreksi"], h["mentah"], h["inlier"],
                                           float(h["n"]), h["cm"], lat, 1.0]))
        ps.publish(String(data="sudut %.2f deg | inlier %.1f%% | titik %d" % (filt, h["inlier"], h["n"])))
        if csvf:
            csvf.write("%.3f,%.3f,%.3f,%.3f,%.2f,%d,%.0f\n" % (now - st["t0"], filt, h["koreksi"], h["mentah"],
                                                               h["inlier"], h["n"], h["cm"]))
            csvf.flush()
        st["n"] += 1
        if now - st["t_log"] >= 3.0:
            rospy.loginfo("sudut %.2f deg inlier %.1f%% | %.1f Hz | hitung %.0f ms" % (
                filt, h["inlier"], st["n"] / (now - st["t_log"]), h["cm"]))
            st["t_log"], st["n"] = now, 0

    rospy.Subscriber(args.topic, Image, cb, queue_size=1, buff_size=2 ** 24)
    rospy.loginfo("demo siap. Menunggu depth di %s ..." % args.topic)
    rospy.spin()


def main():
    ap = argparse.ArgumentParser(description="Slope demo + visualisasi RViz (vision saja).")
    ap.add_argument("--topic", default="/camera/depth/image_raw")
    ap.add_argument("--rate", type=float, default=5.0)
    ap.add_argument("--jendela", type=int, default=3)
    ap.add_argument("--offset-file", default=os.path.join(AKAR, "hasil", "offset_robot_akhir.txt"))
    ap.add_argument("--tinggi", type=float, default=0.35, help="tinggi kamera (m), hanya untuk tampilan")
    ap.add_argument("--stride", type=int, default=4, help="kerapatan awan latar (4 = tiap 4 piksel)")
    ap.add_argument("--tanpa-awan", action="store_true", help="matikan awan titik (jika RViz berat)")
    ap.add_argument("--csv", default=None, help="simpan sudut tiap frame ke CSV (tidak menimpa)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--penuh", action="store_true")
    args, _ = ap.parse_known_args()
    mode_ros(args)


if __name__ == "__main__":
    main()
