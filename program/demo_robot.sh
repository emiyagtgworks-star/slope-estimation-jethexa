#!/bin/bash
# Demo vision: node hitung sudut + visualisasi, lalu RViz. Aman: hanya membaca kamera.
# Pakai (dari folder ~/uji_beb):  bash demo_robot.sh
cd "$(dirname "$0")" || exit 1
OFFSET=hasil/offset_robot_akhir.txt
[ -f "$OFFSET" ] || { echo "Offset $OFFSET tidak ada. Kalibrasi dulu."; exit 1; }
if [ "$1" = "rviz" ]; then
  exec rviz -d slope_robot.rviz
fi
echo "Menjalankan node demo (Ctrl+C untuk berhenti). RViz dibuka di terminal LAIN: bash demo_robot.sh rviz"
exec python3 slope_demo_robot.py --offset-file "$OFFSET" "$@"
