from flask import Flask, render_template, Response, jsonify, request
import cv2
from ultralytics import YOLO
import os
import sys
import threading
import json
import copy

app = Flask(__name__)

# Global variable untuk tracking status webcam
webcam_active = False
webcam_lock = threading.Lock()
current_cap = None

# Global variable untuk tracking deteksi terbaru
latest_detections = {}
detections_lock = threading.Lock()
last_detection_time = None  # Timestamp deteksi terakhir

# Parameter deteksi (dapat disesuaikan)
detection_conf = 0.25  # Confidence threshold (0.0 - 1.0), lebih rendah = lebih banyak deteksi
detection_iou = 0.45   # IoU threshold untuk NMS

# Load penjelasan hukum tajwid
tajwid_explanations = {}
explanations_path = "tajwid_explanations.json"
try:
    if os.path.exists(explanations_path):
        with open(explanations_path, 'r', encoding='utf-8') as f:
            tajwid_explanations = json.load(f)
        print(f"✅ Memuat {len(tajwid_explanations)} penjelasan hukum tajwid")
    else:
        print(f"⚠️  File {explanations_path} tidak ditemukan, penjelasan tidak tersedia")
except Exception as e:
    print(f"⚠️  Error saat memuat penjelasan: {e}")
    tajwid_explanations = {}

# Tentukan model YOLOv8 yang sudah dilatih
model = None
model_path = "best.pt"

# Validasi dan load model
try:
    if not os.path.exists(model_path):
        print(f"⚠️  Warning: File model '{model_path}' tidak ditemukan!")
        print("   Sistem akan berjalan tanpa deteksi YOLOv8 (hanya menampilkan webcam)")
    else:
        print(f"📦 Memuat model YOLOv8 dari '{model_path}'...")
        model = YOLO(model_path)
        print("✅ Model berhasil dimuat!")
except Exception as e:
    print(f"⚠️  Error saat memuat model: {e}")
    print("   Sistem akan berjalan tanpa deteksi YOLOv8 (hanya menampilkan webcam)")
    model = None

def create_error_frame(message):
    """Membuat frame error untuk ditampilkan jika webcam tidak tersedia"""
    import numpy as np
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    cv2.putText(frame, message, (50, 200), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
    cv2.putText(frame, "Pastikan webcam terhubung", (50, 250), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    ret, buffer = cv2.imencode('.jpg', frame)
    return buffer.tobytes()

def create_placeholder_frame(message):
    """Membuat frame placeholder untuk ditampilkan saat webcam belum diaktifkan"""
    import numpy as np
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    # Background gradient
    for i in range(480):
        intensity = int(30 + (i / 480) * 20)
        frame[i, :] = [intensity, intensity, intensity]
    
    # Text
    text_size = cv2.getTextSize(message, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)[0]
    text_x = (640 - text_size[0]) // 2
    cv2.putText(frame, message, (text_x, 240), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    cv2.putText(frame, "Klik tombol 'Mulai Webcam' di bawah", (50, 280), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 2)
    ret, buffer = cv2.imencode('.jpg', frame)
    return buffer.tobytes()

def preprocess_frame(frame):
    """Preprocessing frame untuk meningkatkan akurasi deteksi"""
    import numpy as np
    
    # 1. Convert ke grayscale untuk analisis
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    # 2. Auto brightness adjustment menggunakan CLAHE (Contrast Limited Adaptive Histogram Equalization)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    
    # 3. Convert kembali ke BGR
    enhanced_bgr = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)
    
    # 4. Sharpening untuk meningkatkan detail teks
    kernel = np.array([[-1, -1, -1],
                       [-1,  9, -1],
                       [-1, -1, -1]])
    sharpened = cv2.filter2D(enhanced_bgr, -1, kernel)
    
    # 5. Blending antara original dan sharpened (50-50)
    result = cv2.addWeighted(frame, 0.5, sharpened, 0.5, 0)
    
    # 6. Kontras dan brightness adjustment
    alpha = 1.2  # Kontras (1.0 = normal, >1.0 = lebih kontras)
    beta = 10    # Brightness (0 = normal, >0 = lebih terang)
    result = cv2.convertScaleAbs(result, alpha=alpha, beta=beta)
    
    return result

# Fungsi untuk membuka webcam dengan fallback
def open_webcam():
    """Mencoba membuka webcam dengan beberapa opsi fallback"""
    for camera_id in range(3):  # Coba webcam 0, 1, 2
        cap = None
        try:
            cap = cv2.VideoCapture(camera_id)
            if cap.isOpened():
                # Test membaca frame
                ret, frame = cap.read()
                if ret:
                    print(f"✅ Webcam ditemukan di index {camera_id}")
                    # Set resolusi untuk performa yang lebih baik
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                    cap.set(cv2.CAP_PROP_FPS, 30)
                    return cap
                else:
                    cap.release()
        except Exception as e:
            print(f"⚠️  Error saat mencoba webcam {camera_id}: {e}")
            if cap is not None:
                cap.release()
    return None

# Fungsi untuk menangani video streaming
def gen_frames():
    global webcam_active, current_cap, latest_detections, last_detection_time
    cap = None
    import time
    
    try:
        # Loop utama untuk streaming
        while True:
            with webcam_lock:
                is_active = webcam_active
            
            # Jika webcam tidak aktif, kirim placeholder frame
            if not is_active:
                placeholder_frame = create_placeholder_frame("Klik tombol 'Mulai Webcam' untuk memulai")
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' + placeholder_frame + b'\r\n\r\n')
                time.sleep(0.5)  # Tunggu 0.5 detik untuk frame rate yang lebih baik
                continue
            
            # Jika webcam aktif tetapi belum dibuka, buka webcam
            if cap is None:
                cap = open_webcam()
                current_cap = cap
                
                if cap is None:
                    print("❌ Error: Tidak dapat membuka webcam. Pastikan webcam terhubung.")
                    error_frame = create_error_frame("Webcam tidak ditemukan")
                    yield (b'--frame\r\n'
                           b'Content-Type: image/jpeg\r\n\r\n' + error_frame + b'\r\n\r\n')
                    time.sleep(1)
                    continue
            
            # Baca frame dari webcam
            success, frame = cap.read()
            if not success:
                print("Warning: Tidak dapat membaca frame dari webcam")
                # Coba buka ulang webcam
                if cap is not None:
                    cap.release()
                    cap = None
                    current_cap = None
                time.sleep(0.1)
                continue

            try:
                # Menggunakan YOLOv8 untuk melakukan deteksi objek pada setiap frame
                if model is not None:
                    # Preprocessing frame untuk meningkatkan akurasi
                    processed_frame = preprocess_frame(frame)
                    
                    # Deteksi dengan parameter yang dapat disesuaikan
                    results = model(
                        processed_frame, 
                        conf=detection_conf,      # Confidence threshold
                        iou=detection_iou,        # IoU threshold untuk NMS
                        verbose=False,
                        imgsz=640,                # Ukuran input (bisa disesuaikan: 320, 640, 1280)
                        agnostic_nms=False,       # Class-agnostic NMS
                        max_det=300               # Maksimum deteksi per frame
                    )
                    
                    # Simpan deteksi terbaru untuk ditampilkan di UI
                    detected_classes = {}
                    
                    # Mengakses hasil pertama dari list results
                    if len(results) > 0 and hasattr(results[0], 'plot'):
                        result = results[0]
                        
                        if hasattr(result, 'boxes') and result.boxes is not None:
                            boxes = result.boxes
                            if len(boxes) > 0:
                                # Ambil class names dari model
                                class_names = model.names if hasattr(model, 'names') else {}
                                
                                for box in boxes:
                                    cls = int(box.cls[0]) if hasattr(box, 'cls') and len(box.cls) > 0 else None
                                    conf = float(box.conf[0]) if hasattr(box, 'conf') and len(box.conf) > 0 else 0.0
                                    
                                    if cls is not None and conf >= detection_conf:
                                        class_name = class_names.get(cls, f"class_{cls}")
                                        # Normalize class name untuk matching dengan JSON
                                        class_name_normalized = class_name.lower().strip().replace(' ', '_').replace('-', '_')
                                        
                                        # Simpan dengan confidence tertinggi jika ada duplikat
                                        if class_name_normalized not in detected_classes or conf > detected_classes[class_name_normalized]['confidence']:
                                            detected_classes[class_name_normalized] = {
                                                'confidence': conf,
                                                'class_id': cls,
                                                'original_name': class_name  # Simpan nama asli juga
                                            }
                                            
                                            # Debug: print deteksi
                                            print(f"🎯 Detected: {class_name} (normalized: {class_name_normalized}) - confidence: {conf:.2f}")
                        
                        # Update latest detections HANYA jika ada deteksi baru
                        if len(detected_classes) > 0:
                            with detections_lock:
                                # Simpan deteksi lama untuk debugging
                                old_count = len(latest_detections)
                                
                                # Deep copy untuk memastikan tidak ada reference sharing
                                latest_detections = copy.deepcopy(detected_classes)
                                last_detection_time = time.time()  # Update timestamp
                                
                                print(f"📦 Updated latest_detections: {old_count} -> {len(detected_classes)} classes")
                                print(f"   Classes: {list(detected_classes.keys())}")
                                
                                # Verifikasi SETELAH update - cek langsung dari global
                                verify_count = len(latest_detections)
                                print(f"   ✅ Verification: latest_detections now has {verify_count} items (direct check)")
                                
                                # Verifikasi isi detail
                                if verify_count > 0:
                                    for key, val in latest_detections.items():
                                        print(f"      ✓ {key}: {val.get('original_name', 'N/A')} (conf: {val.get('confidence', 0):.2f})")
                                else:
                                    print(f"      ⚠️  WARNING: latest_detections is EMPTY after update!")
                                    
                                # Double check - verifikasi sekali lagi setelah beberapa operasi
                                double_check = len(latest_detections)
                                if double_check != verify_count:
                                    print(f"      🚨 CRITICAL: latest_detections changed from {verify_count} to {double_check}!")
                        else:
                            # Jika tidak ada deteksi di frame ini, pertahankan deteksi lama
                            # Jangan reset, biarkan deteksi terakhir tetap tersimpan
                            with detections_lock:
                                current_count = len(latest_detections)
                                if current_count > 0:
                                    # Log bahwa kita mempertahankan deteksi lama (jarang)
                                    if int(time.time() * 10) % 100 == 0:  # Log setiap ~10 detik
                                        print(f"💾 Keeping {current_count} old detections (no new detections in this frame)")
                        
                        # Plot dengan konfigurasi yang lebih baik
                        annotated_frame = result.plot(
                            conf=True,            # Tampilkan confidence score
                            labels=True,          # Tampilkan label
                            boxes=True,           # Tampilkan bounding box
                            line_width=2         # Ketebalan garis
                        )
                    else:
                        # Jika tidak ada hasil, JANGAN reset detections
                        # Biarkan deteksi terakhir tetap tersimpan sampai ada deteksi baru
                        # Ini mencegah deteksi hilang saat frame berikutnya tidak ada deteksi
                        annotated_frame = frame
                else:
                    # Jika model tidak tersedia, gunakan frame asli
                    annotated_frame = frame
                    # JANGAN reset detections jika model tidak tersedia
                    # Biarkan deteksi terakhir tetap tersimpan
                    # Hanya reset jika webcam dihentikan
                    # with detections_lock:
                    #     latest_detections = {}
                
                # Mengkonversi frame menjadi format yang dapat ditampilkan di web
                ret, buffer = cv2.imencode('.jpg', annotated_frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
                if not ret:
                    time.sleep(0.03)  # Delay kecil jika encoding gagal
                    continue
                    
                frame_bytes = buffer.tobytes()

                # Mengembalikan frame dalam format yang dapat ditampilkan di browser
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n\r\n')
                
                # Delay kecil untuk mengontrol frame rate (sekitar 30 FPS)
                time.sleep(0.03)
            except Exception as e:
                print(f"Error dalam proses deteksi: {e}")
                import traceback
                traceback.print_exc()
                # Jika terjadi error, JANGAN reset detections
                # Biarkan deteksi terakhir tetap tersimpan
                # Kirim frame asli tanpa deteksi
                try:
                    ret, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
                    if ret:
                        frame_bytes = buffer.tobytes()
                        yield (b'--frame\r\n'
                               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n\r\n')
                except:
                    continue
                
    except Exception as e:
        print(f"❌ Error dalam gen_frames: {e}")
        import traceback
        traceback.print_exc()
    finally:
        # Pastikan webcam ditutup dengan benar
        if cap is not None:
            with webcam_lock:
                if current_cap == cap:
                    current_cap = None
                cap.release()
            print("🔒 Webcam ditutup")

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video')
def video():
    return Response(
        gen_frames(), 
        mimetype='multipart/x-mixed-replace; boundary=frame',
        headers={
            'Cache-Control': 'no-cache, no-store, must-revalidate',
            'Pragma': 'no-cache',
            'Expires': '0'
        }
    )

@app.route('/favicon.ico')
def favicon():
    # Return empty response untuk favicon jika tidak ada file
    return '', 204

@app.route('/webcam/start', methods=['POST'])
def start_webcam():
    global webcam_active, current_cap
    try:
        with webcam_lock:
            if webcam_active:
                return jsonify({'status': 'already_running', 'message': 'Webcam sudah berjalan'}), 200
            
            webcam_active = True
            print("✅ Webcam diaktifkan")
            response = jsonify({'status': 'success', 'message': 'Webcam berhasil diaktifkan'})
            response.headers['Content-Type'] = 'application/json'
            return response, 200
    except Exception as e:
        print(f"❌ Error saat mengaktifkan webcam: {e}")
        import traceback
        traceback.print_exc()
        response = jsonify({'status': 'error', 'message': str(e)})
        response.headers['Content-Type'] = 'application/json'
        return response, 500

@app.route('/webcam/stop', methods=['POST'])
def stop_webcam():
    global webcam_active, current_cap, latest_detections
    try:
        with webcam_lock:
            if not webcam_active:
                response = jsonify({'status': 'already_stopped', 'message': 'Webcam sudah dihentikan'})
                response.headers['Content-Type'] = 'application/json'
                return response, 200
            
            webcam_active = False
            
            # Release webcam jika sedang digunakan
            if current_cap is not None:
                try:
                    current_cap.release()
                    print("🔒 Webcam dihentikan dan ditutup")
                except:
                    pass
                current_cap = None
            
            # Reset detections hanya saat webcam dihentikan
            with detections_lock:
                latest_detections = {}
                print("🔄 Reset latest_detections karena webcam dihentikan")
            
            response = jsonify({'status': 'success', 'message': 'Webcam berhasil dihentikan'})
            response.headers['Content-Type'] = 'application/json'
            return response, 200
    except Exception as e:
        print(f"❌ Error saat menghentikan webcam: {e}")
        import traceback
        traceback.print_exc()
        response = jsonify({'status': 'error', 'message': str(e)})
        response.headers['Content-Type'] = 'application/json'
        return response, 500

@app.route('/webcam/status', methods=['GET'])
def webcam_status():
    global webcam_active
    response = jsonify({'active': webcam_active})
    response.headers['Content-Type'] = 'application/json'
    return response, 200

@app.route('/detection/config', methods=['GET'])
def get_detection_config():
    """Mendapatkan konfigurasi deteksi saat ini"""
    global detection_conf, detection_iou
    response = jsonify({
        'confidence': detection_conf,
        'iou': detection_iou
    })
    response.headers['Content-Type'] = 'application/json'
    return response, 200

@app.route('/detection/latest', methods=['GET'])
def get_latest_detections():
    """Mendapatkan deteksi terbaru dari webcam"""
    global latest_detections, last_detection_time
    import time as time_module
    
    # Ambil snapshot dengan lock
    with detections_lock:
        # Deep copy untuk memastikan nested dictionary ter-copy dengan benar
        detections = copy.deepcopy(latest_detections)
        detection_time = last_detection_time
        
        # Debug: print status SEBELUM copy
        print(f"📡 GET /detection/latest - latest_detections has {len(latest_detections)} items BEFORE copy")
        if len(latest_detections) > 0:
            for key, info in latest_detections.items():
                print(f"   - {key}: {info.get('original_name', key)} (conf: {info.get('confidence', 0):.2f})")
        else:
            print(f"   ⚠️  latest_detections is EMPTY!")
            if detection_time:
                age = time_module.time() - detection_time
                print(f"   Last detection was {age:.2f} seconds ago")
            else:
                print(f"   No detection timestamp available")
    
    # Debug: print status SETELAH copy
    print(f"📡 GET /detection/latest - detections (copy) has {len(detections)} items AFTER copy")
    if len(detections) > 0:
        for key, info in detections.items():
            print(f"   - {key}: {info.get('original_name', key)} (conf: {info.get('confidence', 0):.2f})")
    else:
        print(f"   ⚠️  Copy is also EMPTY!")
    
    # Konversi ke format yang lebih mudah digunakan
    detection_list = []
    for class_name, info in detections.items():
        # Gunakan original_name jika ada, jika tidak gunakan class_name
        display_name = info.get('original_name', class_name)
        detection_list.append({
            'class': display_name,  # Nama asli untuk display
            'class_normalized': class_name,  # Nama normalized untuk lookup
            'confidence': round(info['confidence'], 2),
            'class_id': info['class_id']
        })
    
    # Sort berdasarkan confidence (tertinggi dulu)
    detection_list.sort(key=lambda x: x['confidence'], reverse=True)
    
    # Debug logging
    if len(detection_list) > 0:
        print(f"🔍 Latest detections sent to frontend:")
        for d in detection_list:
            print(f"   - {d['class']} (normalized: {d['class_normalized']}) - confidence: {d['confidence']:.2f}")
    else:
        print(f"⚠️  No detections to send (detection_list is empty)")
    
    response = jsonify({
        'detections': detection_list,
        'count': len(detection_list)
    })
    response.headers['Content-Type'] = 'application/json'
    return response, 200

@app.route('/explanation/<class_name>', methods=['GET'])
def get_explanation(class_name):
    """Mendapatkan penjelasan untuk class tertentu"""
    # Mapping langsung untuk nama yang umum (case-insensitive)
    class_mapping = {
        'idzhar': 'idzhar',
        'idgham': 'idgham',
        'ikhfa': 'ikhfa',
        'iqlab': 'iqlab',
        'ghunnah': 'ghunnah',
        'mim_sukun': 'mim_sukun',
        'mim sukun': 'mim_sukun',
        'mimsukun': 'mim_sukun',
        'mad': 'mad',
        'qalqalah': 'qalqalah'
    }
    
    # Normalize class name dengan berbagai variasi
    class_key = class_name.lower().strip().replace(' ', '_').replace('-', '_')
    
    # Cek mapping langsung dulu
    if class_key in class_mapping:
        class_key = class_mapping[class_key]
    
    # Cari penjelasan
    explanation = tajwid_explanations.get(class_key, None)
    
    # Jika tidak ditemukan, coba variasi lain
    if not explanation:
        # Coba tanpa underscore
        class_key_no_underscore = class_key.replace('_', '')
        for key in tajwid_explanations.keys():
            if key.replace('_', '') == class_key_no_underscore:
                explanation = tajwid_explanations[key]
                class_key = key
                break
    
    # Jika masih tidak ditemukan, cari dengan partial match
    if not explanation:
        class_key_lower = class_key.lower()
        for key in tajwid_explanations.keys():
            if key.lower() in class_key_lower or class_key_lower in key.lower():
                explanation = tajwid_explanations[key]
                class_key = key
                print(f"📝 Found explanation for '{class_name}' using key '{key}' (partial match)")
                break
    
    if explanation:
        print(f"✅ Found explanation for '{class_name}' (key: '{class_key}')")
        response = jsonify({
            'status': 'success',
            'explanation': explanation,
            'matched_key': class_key
        })
    else:
        print(f"⚠️  No explanation found for '{class_name}' (tried key: '{class_key}')")
        print(f"   Available keys: {list(tajwid_explanations.keys())}")
        response = jsonify({
            'status': 'not_found',
            'message': f'Penjelasan untuk "{class_name}" tidak ditemukan',
            'class_name': class_name,
            'tried_key': class_key,
            'available_keys': list(tajwid_explanations.keys())
        })
    
    response.headers['Content-Type'] = 'application/json'
    return response, 200

@app.route('/explanation/all', methods=['GET'])
def get_all_explanations():
    """Mendapatkan semua penjelasan yang tersedia"""
    response = jsonify({
        'explanations': tajwid_explanations,
        'count': len(tajwid_explanations)
    })
    response.headers['Content-Type'] = 'application/json'
    return response, 200

@app.route('/detection/config', methods=['POST'])
def update_detection_config():
    """Mengupdate konfigurasi deteksi"""
    global detection_conf, detection_iou
    try:
        data = request.get_json()
        
        if 'confidence' in data:
            conf = float(data['confidence'])
            if 0.0 <= conf <= 1.0:
                detection_conf = conf
            else:
                return jsonify({'status': 'error', 'message': 'Confidence harus antara 0.0 dan 1.0'}), 400
        
        if 'iou' in data:
            iou = float(data['iou'])
            if 0.0 <= iou <= 1.0:
                detection_iou = iou
            else:
                return jsonify({'status': 'error', 'message': 'IoU harus antara 0.0 dan 1.0'}), 400
        
        response = jsonify({
            'status': 'success',
            'message': 'Konfigurasi berhasil diupdate',
            'confidence': detection_conf,
            'iou': detection_iou
        })
        response.headers['Content-Type'] = 'application/json'
        print(f"📊 Konfigurasi deteksi diupdate: conf={detection_conf}, iou={detection_iou}")
        return response, 200
    except Exception as e:
        print(f"❌ Error saat update konfigurasi: {e}")
        response = jsonify({'status': 'error', 'message': str(e)})
        response.headers['Content-Type'] = 'application/json'
        return response, 500

if __name__ == '__main__':
    # Development server - Warning ini normal untuk development
    # Untuk production, gunakan WSGI server seperti Waitress atau Gunicorn
    print("\n" + "="*70)
    print("🚀 SERVER DETEKSI TAJWID - YOLOv8")
    print("="*70)
    print(f"📦 Model: {'✅ Dimuat' if model is not None else '⚠️  Tidak tersedia'}")
    print("📹 Pastikan webcam terhubung dan tidak digunakan aplikasi lain")
    print("🌐 Buka browser dan akses: http://localhost:5000")
    print("="*70)
    print("💡 Tekan Ctrl+C untuk menghentikan server\n")
    
    try:
        app.run(debug=True, host='0.0.0.0', port=5000, use_reloader=False)
    except KeyboardInterrupt:
        print("\n\n👋 Server dihentikan oleh user")
    except Exception as e:
        print(f"\n\n❌ Error saat menjalankan server: {e}")
        sys.exit(1)
