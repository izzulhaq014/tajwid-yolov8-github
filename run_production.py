"""
File untuk menjalankan aplikasi dalam mode production menggunakan Waitress WSGI server.
Gunakan file ini untuk deployment production.

Cara menjalankan:
    python run_production.py

Atau install waitress terlebih dahulu:
    pip install waitress
"""

from waitress import serve
from app import app

if __name__ == '__main__':
    print("\n" + "="*60)
    print("🚀 Server Production Flask dengan Waitress")
    print("📹 Pastikan webcam terhubung dan tidak digunakan aplikasi lain")
    print("🌐 Buka browser dan akses: http://localhost:5000")
    print("="*60 + "\n")
    
    # Menjalankan server dengan Waitress (production-ready)
    # threads: jumlah thread untuk menangani request
    # host: alamat IP (0.0.0.0 untuk semua interface)
    # port: port yang digunakan
    serve(app, host='0.0.0.0', port=5000, threads=4)

