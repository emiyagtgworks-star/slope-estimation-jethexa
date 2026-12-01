#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
slope_node.py -- estimasi kemiringan (slope) dari depth camera, untuk JetHexa (ROS Melodic).
Kompatibel Python 2.7 dan 3.x. Tanpa open3d (RANSAC dengan numpy), parameter SAMA
dengan analisis beku di laptop: sdk_361, threshold 0.01 m, 3 titik, 1000 iterasi.

Butuh di folder yang sama: slope_core.py (dibuat buat_core.py di laptop).

MODE
  1) Replay (tanpa ROS, tanpa kamera) - uji hasil Jetson = laptop:
       python slope_node.py --replay DIR_NPY [--bandingkan ringkasan_visual.csv]
  2) Rekam frame dari kamera robot (untuk dianalisis ulang di laptop):
       python slope_node.py --rekam 15 --out rekaman_datar
  3) Kalibrasi offset flat (robot berdiri di lantai datar):
       python slope_node.py --kalibrasi 30
  4) Jalan terus (publish ke ROS):
       python slope_node.py
Opsi umum: --topic /camera/depth/image_raw  --rate 5  --offset-file offset.txt
Topic keluaran:
  /slope/angle        Float32  sudut (derajat), rata-rata 3 frame valid terakhir, sudah dikoreksi offset
  /slope/angle_frame  Float32  sudut per frame, sudah dikoreksi offset
  /slope/info         Float32MultiArray [angle, angle_frame, angle_raw, inlier_pct,
                                         n_titik, compute_ms, latency_ms, valid(1/0)]
"""
from __future__ import print_function, division
import argparse
import csv
import glob
import math
import os
import sys
import time

import numpy as np

AKAR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AKAR)
try:
    import slope_core
except ImportError:
    sys.exit("[ERROR] slope_core.py tidak ada di %s. Buat di laptop: python buat_core.py" % AKAR)

# ---- parameter beku (sdk_361), sama dengan analisis di laptop --------------
F, CX, CY = 380.1799, 305.9266, 234.5504
JARAK = 0.01
ITERASI = 1000
Z_MIN, Z_MAX = 0.3, 3.0
UKURAN_HARUS = (480, 640)          # tinggi, lebar gambar depth saat data laptop diambil
SUBSAMPEL = 4000                   # titik untuk menilai tiap kandidat bidang (kecepatan)


def titik_3d(depth, roi):
    r0, r1, c0, c1 = roi
    sub = depth[r0:r1, c0:c1].astype(np.float64)
    v, u = np.mgrid[r0:r1, c0:c1]
    Z = sub / 1000.0
    ok = (Z > Z_MIN) & (Z < Z_MAX)
    X = (u - CX) * Z / F
    Y = (v - CY) * Z / F
    return np.stack([X[ok], Y[ok], Z[ok]], axis=1)


def ransac_bidang(P, rng, penuh=False):
    N = len(P)
    ids = rng.randint(0, N, size=(ITERASI, 3))
    a, b, c = P[ids[:, 0]], P[ids[:, 1]], P[ids[:, 2]]
    nr = np.cross(b - a, c - a)
    pj = np.linalg.norm(nr, axis=1)
    bagus = pj > 1e-9
    nr = nr[bagus] / pj[bagus][:, None]
    d = -np.sum(nr * a[bagus], axis=1)
    if len(nr) == 0:
        return None
    if penuh or N <= SUBSAMPEL:
        Ps = P
    else:
        Ps = P[rng.choice(N, SUBSAMPEL, replace=False)]
    jarak = np.abs(Ps.dot(nr.T) + d[None, :])
    skor = (jarak < JARAK).sum(axis=0)
    k = int(np.argmax(skor))
    n, dd = nr[k], d[k]
    inl = np.abs(P.dot(n) + dd) < JARAK
    return n, dd, inl


def sudut_dari_normal(n):
    if n[1] > 0:
        n = -n
    return math.degrees(math.atan2(-n[2], -n[1]))


def proses_frame(depth, rng, penuh=False):
    """Kembalikan dict(sudut_mentah, inlier, n_titik) atau None kalau gagal."""
    roi = slope_core.cari_roi(depth)
    if roi is None:
        return None
    P = titik_3d(depth, roi)
    if len(P) < 500:
        return None
    hasil = ransac_bidang(P, rng, penuh)
    if hasil is None:
        return None
    n, d, inl = hasil
    return {"mentah": sudut_dari_normal(n), "inlier": 100.0 * inl.sum() / len(P),
            "n": len(P), "roi": roi}


def baca_offset(path):
    try:
        with open(path) as f:
            return float(f.read().strip())
    except Exception:
        return None


# ============================ MODE REPLAY ===================================
def mode_replay(args):
    berkas = sorted(glob.glob(os.path.join(args.replay, "*.npy")))
    if not berkas:
        sys.exit("[ERROR] tidak ada .npy di %s" % args.replay)
    rng = np.random.RandomState(args.seed)
    ref = {}
    if args.bandingkan:
        with open(args.bandingkan) as f:
            for r in csv.DictReader(f):
                ref[r["nama"]] = float(r["sudut_kamera_analisis"])
    waktu, selisih, baris = [], [], []
    for i, fn in enumerate(berkas, 1):
        nama = os.path.splitext(os.path.basename(fn))[0]
        depth = np.load(fn)
        t0 = time.time()
        h = proses_frame(depth, rng, args.penuh)
        dt = (time.time() - t0) * 1000.0
        if h is None:
            print("[%d/%d] %s: GAGAL (ROI/titik)" % (i, len(berkas), nama))
            continue
        waktu.append(dt)
        txt = ""
        if nama in ref:
            sel = h["mentah"] - ref[nama]
            selisih.append(sel)
            txt = "  laptop %.2f  selisih %+.2f" % (ref[nama], sel)
        print("[%d/%d] %s  sudut %.2f  inlier %.1f%%  %.0f ms%s" % (
            i, len(berkas), nama, h["mentah"], h["inlier"], dt, txt))
        baris.append([nama, round(h["mentah"], 3), round(h["inlier"], 2), round(dt, 1)])
    out = os.path.join(AKAR, "hasil_replay.csv")
    with open(out, "w") as f:
        w = csv.writer(f)
        w.writerow(["nama", "sudut_mentah", "inlier_pct", "ms"])
        w.writerows(baris)
    print("\n== RINGKASAN REPLAY ==")
    print("frame diproses: %d/%d   waktu/frame: rata-rata %.0f ms, p95 %.0f ms (maks ~%.1f FPS)" % (
        len(waktu), len(berkas), np.mean(waktu), np.percentile(waktu, 95), 1000.0 / np.mean(waktu)))
    if selisih:
        s = np.array(selisih)
        print("selisih vs laptop (derajat): rata-rata %+.3f, rata-rata mutlak %.3f, SD %.3f, maks mutlak %.3f" % (
            s.mean(), np.abs(s).mean(), s.std(), np.abs(s).max()))
        ok = abs(s.mean()) < 0.15 and np.abs(s).max() < 0.5
        print("PENILAIAN: %s" % ("LOLOS (Jetson ~ laptop)" if ok else "PERIKSA (selisih terlalu besar)"))
    print("Hasil tersimpan: %s" % out)


# ============================ MODE ROS ======================================
def ambil_depth(msg):
    enc = msg.encoding.lower()
    if enc in ("16uc1", "mono16"):
        a = np.frombuffer(msg.data, dtype=np.uint16).reshape(msg.height, msg.width)
    elif enc == "32fc1":
        a = (np.frombuffer(msg.data, dtype=np.float32).reshape(msg.height, msg.width) * 1000.0)
        a = np.nan_to_num(a).astype(np.uint16)
    else:
        raise ValueError("encoding depth tidak dikenal: %s" % msg.encoding)
    return a


def mode_ros(args):
    import rospy
    from sensor_msgs.msg import Image
    from std_msgs.msg import Float32, Float32MultiArray

    rospy.init_node("slope_estimator", anonymous=False)
    rng = np.random.RandomState(args.seed)
    offset = baca_offset(args.offset_file)
    if args.kalibrasi == 0 and args.rekam == 0:
        if offset is None:
            rospy.logwarn("offset.txt belum ada -> offset=0. Jalankan --kalibrasi dulu di lantai datar.")
            offset = 0.0
        rospy.loginfo("offset flat = %+.3f deg" % offset)

    pub_f = pub_a = pub_i = None
    if args.kalibrasi == 0 and args.rekam == 0:
        pub_a = rospy.Publisher("/slope/angle", Float32, queue_size=1)
        pub_f = rospy.Publisher("/slope/angle_frame", Float32, queue_size=1)
        pub_i = rospy.Publisher("/slope/info", Float32MultiArray, queue_size=1)

    st = {"last": 0.0, "hist": [], "kal": [], "rek": 0, "ukuran_ok": None,
          "t_log": time.time(), "n_log": 0, "cm": [], "lat": []}
    periode = 1.0 / args.rate
    if args.rekam:
        os.makedirs(args.out)  # gagal jika sudah ada, supaya data lama tidak tertimpa

    def cb(msg):
        if st.get("selesai"):
            return
        now = time.time()
        if now - st["last"] < periode:
            return
        st["last"] = now
        try:
            depth = ambil_depth(msg)
        except Exception as e:
            rospy.logerr(str(e))
            return
        if st["ukuran_ok"] is None:
            st["ukuran_ok"] = (depth.shape == UKURAN_HARUS)
            rospy.loginfo("ukuran depth %s, encoding %s" % (str(depth.shape), msg.encoding))
            if not st["ukuran_ok"]:
                rospy.logwarn("UKURAN BEDA dari data laptop %s -> intrinsik sdk_361 tidak berlaku! "
                              "Atur resolusi depth ke 640x360 atau kalibrasi ulang." % str(UKURAN_HARUS))
        if args.rekam:
            nama = os.path.join(args.out, "rekam_%s_%03d.npy" % (time.strftime("%Y%m%d_%H%M%S"), st["rek"]))
            np.save(nama, depth)
            st["rek"] += 1
            rospy.loginfo("tersimpan %d/%d" % (st["rek"], args.rekam))
            if st["rek"] >= args.rekam:
                st["selesai"] = True
                rospy.signal_shutdown("selesai merekam")
            return
        t0 = time.time()
        h = proses_frame(depth, rng, args.penuh)
        cm = (time.time() - t0) * 1000.0
        stamp = msg.header.stamp.to_sec() if msg.header.stamp.to_sec() > 0 else None
        lat = (rospy.Time.now().to_sec() - stamp) * 1000.0 if stamp else float("nan")
        if h is None:
            if pub_i is not None:
                pub_i.publish(Float32MultiArray(data=[float("nan")] * 7 + [0.0]))
            rospy.logwarn_throttle(2, "frame gagal (ROI/titik tidak cukup)")
            return
        if args.kalibrasi:
            st["kal"].append(h["mentah"])
            rospy.loginfo("kalibrasi %d/%d  mentah %.2f" % (len(st["kal"]), args.kalibrasi, h["mentah"]))
            if len(st["kal"]) >= args.kalibrasi:
                st["selesai"] = True
                v = np.array(st["kal"])
                with open(args.offset_file, "w") as f:
                    f.write("%.4f\n" % v.mean())
                rospy.loginfo("OFFSET = %+.3f deg (SD %.3f, n=%d) -> disimpan di %s" % (
                    v.mean(), v.std(), len(v), args.offset_file))
                rospy.signal_shutdown("kalibrasi selesai")
            return
        koreksi = h["mentah"] - offset
        st["hist"].append(koreksi)
        st["hist"] = st["hist"][-args.jendela:]
        filt = float(np.mean(st["hist"]))
        pub_a.publish(Float32(data=filt))
        pub_f.publish(Float32(data=koreksi))
        pub_i.publish(Float32MultiArray(data=[filt, koreksi, h["mentah"], h["inlier"],
                                              float(h["n"]), cm, lat, 1.0]))
        st["n_log"] += 1
        st["cm"].append(cm)
        if lat == lat:
            st["lat"].append(lat)
        if now - st["t_log"] >= 3.0:
            dur = now - st["t_log"]
            rospy.loginfo("sudut %.2f deg (frame %.2f) inlier %.1f%% | %.1f Hz | hitung %.0f ms | latensi %.0f ms" % (
                filt, koreksi, h["inlier"], st["n_log"] / dur, np.mean(st["cm"]),
                np.mean(st["lat"]) if st["lat"] else float("nan")))
            st["t_log"], st["n_log"], st["cm"], st["lat"] = now, 0, [], []

    rospy.Subscriber(args.topic, Image, cb, queue_size=1, buff_size=2 ** 24)
    rospy.loginfo("menunggu depth di %s ..." % args.topic)
    rospy.spin()


def main():
    ap = argparse.ArgumentParser(description="Slope estimator (Jetson/ROS).")
    ap.add_argument("--replay", help="folder .npy untuk uji tanpa kamera")
    ap.add_argument("--bandingkan", help="ringkasan_visual.csv dari laptop (untuk --replay)")
    ap.add_argument("--rekam", type=int, default=0, help="rekam N frame depth dari kamera")
    ap.add_argument("--out", default="rekaman", help="folder keluaran untuk --rekam")
    ap.add_argument("--kalibrasi", type=int, default=0, help="rata-rata N frame di lantai datar -> offset")
    ap.add_argument("--topic", default="/camera/depth/image_raw")
    ap.add_argument("--rate", type=float, default=5.0, help="maks frame diproses per detik")
    ap.add_argument("--jendela", type=int, default=3, help="jumlah frame untuk rata-rata /slope/angle")
    ap.add_argument("--offset-file", default=os.path.join(AKAR, "offset.txt"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--penuh", action="store_true", help="nilai kandidat RANSAC pada semua titik (lebih lambat)")
    args, _ = ap.parse_known_args()
    if args.replay:
        mode_replay(args)
    else:
        mode_ros(args)


if __name__ == "__main__":
    main()
