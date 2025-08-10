import speech_recognition as sr
import google.generativeai as genai
from piper import PiperVoice
import sounddevice as sd
import numpy as np
import whisper
import os
import torch # Whisper có thể cần thư viện này

# --- KHỞI TẠO CÁC MÔ HÌNH (CHẠY LOCAL) ---
print("Đang tải các mô hình, vui lòng chờ...")

# Kiểm tra xem có GPU không, nếu không thì dùng CPU
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Whisper sẽ chạy trên: {device}")

# Tải mô hình Whisper (chọn 'base' cho nhẹ, hoặc 'medium' nếu máy mạnh)
whisper_model = whisper.load_model("small", device=device)
print("✅ Tải xong mô hình Whisper.")

# Tải mô hình giọng nói Piper từ file bạn đã download
voice_model_path = r'C:\AI\voice\vi_VN-25hours_single-low.onnx'
piper_voice = PiperVoice.load(voice_model_path)
print("✅ Tải xong mô hình giọng nói Piper.")


# --- CẤU HÌNH API KEY MIỄN PHÍ CỦA GOOGLE ---
try:
    GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
    if not GOOGLE_API_KEY:
        raise ValueError("API key của Google không được tìm thấy trong biến môi trường.")
    genai.configure(api_key=GOOGLE_API_KEY)
except ValueError as e:
    print(f"Lỗi: {e}")
    exit()

# --- KHỞI TẠO BỘ NÃO GEMINI VÀ LỊCH SỬ HỘI THOẠI ---
gemini_model = genai.GenerativeModel('gemini-1.5-flash')
chat = gemini_model.start_chat(history=[])


def listen_for_speech():
    """Thu âm và chuyển thành văn bản bằng Whisper (chạy local)."""
    r = sr.Recognizer()
    with sr.Microphone() as source:
        print("\n💡 Đang nghe...")
        r.adjust_for_ambient_noise(source, duration=1)
        try:
            audio = r.listen(source, timeout=10, phrase_time_limit=30)
        except sr.WaitTimeoutError:
            return None

    print("👂 Đã ghi nhận giọng nói, đang xử lý...")
    try:
        # Ghi âm thanh vào file tạm thời
        with open("speech.wav", "wb") as f:
            f.write(audio.get_wav_data())
        
        # Dùng Whisper local để nhận dạng
        result = whisper_model.transcribe("speech.wav", language="vi", fp16=torch.cuda.is_available())
        text = result['text']
        
        if text:
            print(f"👨 Bạn nói: {text}")
        return text
    except Exception as e:
        print(f"💥 Lỗi khi chạy Whisper local: {e}")
        return None

def think_and_respond(text):
    """Gửi văn bản đến Google Gemini và nhận lại câu trả lời."""
    print("🧠 AI đang suy nghĩ...")
    try:
        response = chat.send_message(text)
        ai_response = response.text
        print(f"🤖 AI trả lời: {ai_response}")
        return ai_response
    except Exception as e:
        print(f"💥 Lỗi khi gọi Gemini API: {e}")
        return "Xin lỗi, tôi đang gặp sự cố khi suy nghĩ."
def speak_text(text):
    """Tổng hợp giọng nói bằng Piper và phát ra loa (Phiên bản gỡ lỗi cuối cùng)."""
    if not text or not text.strip():
        print("🔊 AI không có gì để nói.")
        return

    print("🔊 AI đang chuẩn bị nói...")
    try:
        sample_rate = piper_voice.config.sample_rate
        
        # Mở một stream để phát âm thanh ra loa
        with sd.OutputStream(samplerate=sample_rate, channels=1, dtype='int16') as stream:
            print("-> Đã mở stream âm thanh. Bắt đầu phát...")
            
            audio_generated = False
            # Lặp qua từng chunk (mẩu) âm thanh mà dây chuyền sản xuất Piper tạo ra
            for i, audio_chunk in enumerate(piper_voice.synthesize(text)):
                
                # In ra thông tin gỡ lỗi cho chunk đầu tiên
                if i == 0:
                    print(f"--- THÔNG TIN GỠ LỖI ---")
                    print(f"Kiểu dữ liệu của chunk là: {type(audio_chunk)}")
                    print(f"--------------------------")

                # Giả định chunk là một đối tượng và có thuộc tính .audio chứa dữ liệu bytes
                # Đây là cách truy cập đúng vào dữ liệu âm thanh
                raw_audio_bytes = audio_chunk.audio
                
                # Chuyển đổi dữ liệu bytes thô thành mảng số để phát
                numpy_data = np.frombuffer(raw_audio_bytes, dtype=np.int16)
                
                # Ghi mảng số này vào stream để phát ra loa
                stream.write(numpy_data)
                audio_generated = True

            if audio_generated:
                print("-> Đã phát xong!")
            else:
                print("-> Cảnh báo: Piper không tạo ra âm thanh cho văn bản này.")

    except Exception as e:
        print(f"💥 Lỗi khi chạy Piper TTS hoặc phát âm thanh: {e}")

# --- VÒNG LẶP CHÍNH CỦA CHƯƠG TRÌNH ---
if __name__ == "__main__":
    speak_text("Hello, I am Alpha. The free assistant is ready.")
    
    while True:
        try:
            user_input = listen_for_speech()
            if user_input:
                ai_response_text = think_and_respond(user_input)
                speak_text(ai_response_text)
        except KeyboardInterrupt:
            print("\n👋 Tạm biệt!")
            break
        except Exception as e:
            print(f"Một lỗi không mong muốn đã xảy ra: {e}")