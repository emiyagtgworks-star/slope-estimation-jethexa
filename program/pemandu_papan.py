#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Pemandu uji PAPAN TRIPLEK (miring): kamu cukup tekan Enter tiap ulangan.
# Beda dengan pemandu_tangga.py: cukup --H dan --L (D dihitung otomatis = akar(L^2-H^2)).
# Sudut dihitung sendiri: sudut = mentah - offset (dari file). Mendeteksi kamera bergeser.
# Pakai:
#   python3 pemandu_papan.py --H 10.3 --L 30 --hp 20.1 --offset-file hasil/offset_papan_awal.txt --out hasil/papan_20.csv
from __future__ import print_function
import argparse, csv, math, os, sys, time
import rospy, rostopic

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--H", type=float, required=True, help="beda tinggi permukaan papan: tepi atas - tepi bawah (cm)")
    p.add_argument("--L", type=float, required=True, help="panjang permukaan papan yang miring (cm)")
    p.add_argument("--hp", type=float, default=None, help="rata-rata bacaan clinometer HP (derajat), dicatat di label")
    p.add_argument("--offset-file", required=True)
    p.add_argument("--info", default="/slope/info")
    p.add_argument("--n", type=int, default=10, help="frame per ulangan")
    p.add_argument("--ulangan", type=int, default=10)
    p.add_argument("--toleransi", type=float, default=0.3, help="batas geser sudut mentah (deg)")
    p.add_argument("--out", default="hasil/data_papan.csv")
    p.add_argument("--cek", action="store_true", help="cek-balik: rekam 1 ulangan sebagai cek (ulangan=99)")
    p.add_argument("--paksa", action="store_true", help="abaikan cek ukuran (tidak disarankan)")
    a = p.parse_args()

    if a.H <= 0 or a.H >= a.L:
        print("H harus > 0 dan lebih kecil dari L. Ukur ulang."); sys.exit(1)
    ref_a = math.degrees(math.asin(a.H / a.L))
    print("Sudut acuan meteran asin(H/L) = %.2f deg  (H=%.1f cm, L=%.1f cm)" % (ref_a, a.H, a.L))
    if a.hp is not None:
        print("Clinometer HP = %.2f deg  (selisih dari meteran %+.2f deg)" % (a.hp, a.hp - ref_a))
        if abs(a.hp - ref_a) > 1.5 and not a.paksa:
            print("\nMETERAN dan HP beda > 1,5 deg. Ukur ulang H dan L (atau cek posisi HP), lalu jalankan lagi."); sys.exit(1)
    try:
        th0 = float(open(a.offset_file).read().split()[0].replace(",", "."))
    except Exception as e:
        print("Tidak bisa membaca offset dari %s (%s)" % (a.offset_file, e)); sys.exit(1)
    print("Offset dipakai: %.4f deg (dari %s)" % (th0, a.offset_file))
    if abs(th0) > 15:
        print("PERINGATAN: offset %.1f deg tidak wajar (biasanya -6 sampai +6). Kalibrasi mungkin salah (lihat dinding?)." % th0)
        sys.exit(1)

    rospy.init_node("pemandu_papan", anonymous=True)
    cls = rostopic.get_topic_class(a.info, blocking=True)[0]
    st = {"buf": [], "on": False}
    def cb(m):
        if st["on"] and len(m.data) >= 8 and m.data[7] > 0.5:
            st["buf"].append(tuple(float(x) for x in m.data))
    rospy.Subscriber(a.info, cls, cb)

    header = ["waktu", "tipe", "label", "ulangan", "H_cm", "sudut_ref_deg", "frame_ke", "sudut_ukur_deg", "error_deg", "info_node"]
    exist = {}
    base_raw = None
    if os.path.exists(a.out):
        with open(a.out) as f:
            for row in csv.DictReader(f):
                try:
                    u = int(float(row["ulangan"]))
                    exist.setdefault(u, []).append(row)
                    if u == 1 and base_raw is None:
                        base_raw = float(row["info_node"].strip("()\"").split(",")[2])
                except Exception:
                    pass
    new = not os.path.exists(a.out)
    f = open(a.out, "a"); w = csv.writer(f)
    if new:
        w.writerow(header); f.flush()

    def rekam(u):
        st["buf"] = []; st["on"] = True; t0 = time.time()
        while len(st["buf"]) < a.n and time.time() - t0 < 30 and not rospy.is_shutdown():
            time.sleep(0.05)
        st["on"] = False
        return list(st["buf"])

    todo = [99] if a.cek else [u for u in range(1, a.ulangan + 1) if u not in exist]
    if not todo:
        print("Semua %d ulangan sudah ada di %s." % (a.ulangan, a.out)); return
    print("\nSudah ada: %s | Akan direkam: %s" % (sorted(exist.keys()) or "-", todo))
    print("Aturan: JANGAN sentuh kamera/kursi. Tekan Enter untuk rekam, q untuk berhenti.\n")
    for u in todo:
        s = input("ULANGAN %s: tekan Enter untuk rekam (q = berhenti): " % ("CEK-BALIK" if u == 99 else u)).strip().lower()
        if s == "q":
            print("Berhenti. Jalankan lagi perintah yang sama untuk lanjut."); break
        buf = rekam(u)
        if len(buf) < a.n:
            print("DATA KURANG (%d/%d frame). Cek node, kamera, dan ROI. Ulangan ini TIDAK disimpan." % (len(buf), a.n)); continue
        raws = [b[2] for b in buf]
        mean_raw = sum(raws) / len(raws)
        if base_raw is None and u != 99:
            base_raw = mean_raw
        ukur = [r - th0 for r in raws]
        errs = [x - ref_a for x in ukur]
        inl = sum(b[3] for b in buf) / len(buf)
        geser = (mean_raw - base_raw) if base_raw is not None else 0.0
        for i, (b, x, e) in enumerate(zip(buf, ukur, errs), 1):
            w.writerow([time.strftime("%H:%M:%S"), "papan", ("papan_hp%.2f" % a.hp if a.hp is not None else "papan"), u, a.H, "%.2f" % ref_a, i, "%.2f" % x, "%.2f" % e, "(" + ", ".join(repr(v) for v in b) + ")"])
        f.flush()
        print("TERSIMPAN %d frame | mentah %.2f | sudut %.2f | acuan %.2f | galat %+.2f | inlier %.1f%%" % (len(buf), mean_raw, sum(ukur) / len(ukur), ref_a, sum(errs) / len(errs), inl))
        if abs(geser) > a.toleransi:
            print("*** PERINGATAN: sudut mentah bergeser %+.2f deg dari ulangan 1 -> KAMERA KEMUNGKINAN BERGESER. Cek, perbaiki, ulangi dari ulangan 1. ***" % geser)
        elif u == 99:
            print("CEK-BALIK OK: selisih dari ulangan 1 = %+.2f deg" % geser)
        if inl < 90:
            print("PERINGATAN: inlier %.1f%% rendah. ROI mungkin jatuh di celah/latar. Cek gambar tahap." % inl)
    f.close()
    print("\nSelesai sudut ini. Lanjut sudut berikutnya (ganti ganjal, ukur H, HP). Setelah semua sudut: kalibrasi akhir.")

if __name__ == "__main__":
    main()
