import streamlit as st
import cv2
import numpy as np
from cv2 import dnn_superres
from PIL import Image
import io
import os
import urllib.request

# Fungsi untuk mendownload model FSRCNN otomatis
def pastikan_model_ada(skala):
    model_name = f"FSRCNN_x{skala}.pb"
    # Link sekarang mengarah ke model FSRCNN
    url = f"https://github.com/Saafke/FSRCNN_Tensorflow/raw/master/models/{model_name}"
    
    if not os.path.exists(model_name):
        pesan = st.info(f"⬇️ Sedang mengunduh 'otak' AI baru ({model_name})...")
        try:
            urllib.request.urlretrieve(url, model_name)
            pesan.success("✅ Unduhan selesai!")
        except Exception as e:
            st.error(f"Gagal mengunduh: {e}")

# Fungsi untuk memuat model AI FSRCNN
@st.cache_resource
def load_model(skala):
    sr = dnn_superres.DnnSuperResImpl_create()
    model_name = f"FSRCNN_x{skala}.pb"
        
    try:
        sr.readModel(model_name)
        # NAMA MODEL DIUBAH MENJADI fsrcnn
        sr.setModel("fsrcnn", skala)
        return sr
    except Exception as e:
        return None

# --- TAMPILAN WEB ---
st.title("Aplikasi Image Upscaler AI 🚀 (Versi Ringan & Cepat)")
st.write("Menggunakan AI FSRCNN agar ramah untuk server gratis!")

col1, col2 = st.columns(2)
with col1:
    uploaded_file = st.file_uploader("1. Pilih gambar...", type=["jpg", "jpeg", "png"])
with col2:
    st.write("2. Pilih Skala Pembesaran:")
    pilihan_skala = st.radio("Skala:", (2, 4), format_func=lambda x: f"{x}x Lipat")

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    width, height = image.size
    total_pixels = width * height
    
    st.write("---")
    st.write(f"**Dimensi Asli:** {width} x {height} piksel")
    st.image(image, caption="Gambar Asli", use_column_width=True)

    # Batas aman dinaikkan karena FSRCNN sangat ringan
    batas_piksel = 1000000 if pilihan_skala == 4 else 2000000
    
    if total_pixels > batas_piksel:
        st.error(f"⚠️ Gambar terlalu besar untuk skala {pilihan_skala}x! (Total: {total_pixels:,} piksel). "
                 f"Maksimal yang diizinkan adalah {batas_piksel:,} piksel.")
    else:
        if st.button(f"Upscale {pilihan_skala}x Sekarang"):
            
            pastikan_model_ada(pilihan_skala)
            sr = load_model(pilihan_skala)
            
            if sr is None:
                st.error(f"❌ Model AI gagal dimuat.")
            else:
                with st.spinner(f'Memproses gambar super cepat...'):
                    img_array = np.array(image)
                    img_bgr = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)

                    result_bgr = sr.upsample(img_bgr)

                    result_rgb = cv2.cvtColor(result_bgr, cv2.COLOR_BGR2RGB)
                    result_image = Image.fromarray(result_rgb)

                    st.success(f"✅ Upscaling {pilihan_skala}x Selesai!")
                    
                    st.write(f"**Dimensi Hasil:** {result_image.size[0]} x {result_image.size[1]} piksel")
                    st.image(result_image, caption=f"Hasil Upscale {pilihan_skala}x", use_column_width=True)
                    
                    buf = io.BytesIO()
                    result_image.save(buf, format="PNG")
                    byte_im = buf.getvalue()
                    
                    st.download_button(
                        label=f"⬇️ Download Gambar Hasil ({pilihan_skala}x)",
                        data=byte_im,
                        file_name=f"hasil_fsrcnn_{pilihan_skala}x.png",
                        mime="image/png"
                    )
