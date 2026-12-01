# ขั้นตอนทำงานบนเครื่อง RTX 4090

เป้าหมายของรอบนี้คือรัน checkpoint จริงทั้งสองตัว ฝึก temporal refiner รอบสั้น วัดบน test split เดียวกัน และทำ Markdown report ที่ย้อนดูผลได้

## 1. ตรวจเครื่องและตั้ง environment

เปิด repo จาก root ตรวจ `nvidia-smi`, พื้นที่สำหรับ cache ของ checkpoint ทั้งสอง และ `ffmpeg -encoders` ว่ามี libx264 สร้าง virtual environment แยก ติดตั้ง PyTorch แบบ CUDA กับ torchvision รุ่นที่ตรงกัน จากนั้นติดตั้ง `python -m pip install -r requirements-tas.txt` ใน environment เดียวกับ Jupyter ยืนยันว่า `torch.cuda.is_available()` เป็นจริง บันทึก GPU, driver, Python, PyTorch และ Transformers ที่ใช้

## 2. รันชุดสังเคราะห์ด้วยโมเดลจริงก่อน

เปิด `qwen_asrf_vs_timelens2.ipynb` จาก root ของ repo ใช้ `MANIFEST=None` โดยสคริปต์จะสร้างคลิปสั้น 6 คลิป (train 4, test 2) รันเซลล์ดาวน์โหลด Qwen3.5-4B และ TimeLens2-4B เข้า Hugging Face cache แล้วรัน inference ทีละโมเดล ตรวจว่ามี raw responses และ predictions.json ของทั้งสองฝั่ง เปิดดูอย่างน้อยหนึ่งคำตอบของแต่ละตัวเพื่อเช็กหน่วยเวลาและ JSON หากเจอ OOM ให้ลด FPS หรือความยาวคลิป แล้วบันทึกการตั้งค่าที่ใช้จริงกับทั้งสองโมเดล

## 3. เตรียมชุดข้อมูลจริง

ใช้คลิปพร้อม human annotations และเริ่มจากชุดเล็กที่มี action ซ้ำ มีช่วง background และมี action ที่ไม่ปรากฏในบางคลิป ใช้ manifest ตามตัวอย่างใน README และตั้ง `MANIFEST` กับ `ROOT` แยกจากรอบสังเคราะห์ แบ่ง train/test ตามวิดีโอต้นทางหรือผู้เข้าร่วมก่อนตัดเป็นคลิปยาวไม่เกิน 60 วินาที ตรวจว่า duration, ขอบช่วง และเวลาอ้างอิงตรงกับคลิป และให้ label vocabulary เดียวกันกับทุกวิธี หากปรับ prompt หรือกฎรวมช่วงให้ใช้ train หรือ validation แยกจาก test

คลิปฟุตบอลเดิมใช้ดูผลเชิงคุณภาพได้ ป้ายจากแหล่งเดิมเป็น metadata ระดับเหตุการณ์ที่สร้างโดยโมเดล หากใช้วัด TAS ต้องมีผู้ตรวจและติดป้ายเวลาใหม่ หรือใช้ชุดอื่นที่มี annotation ดังกล่าว หากยังไม่มีชุดจริง ให้ทำรายงานรอบสังเคราะห์และระบุสิ่งที่ยังขาด

## 4. ทำนาย ฝึก และประเมิน

1. รัน Qwen3.5 ให้คืน timeline แบบ fixed-label และ TimeLens2 ให้ค้นทุก label แล้วรวมเป็น timeline ตรวจช่วงทับกัน ช่วงว่าง action ที่เกิดซ้ำ และตัวอย่างที่มี JSON ผิด
2. เก็บคะแนนก่อนปรับช่วงทั้งสองฝั่ง จากนั้นฝึก refiner 5 epochs แยกตามผลทำนายของแต่ละ VLM บน train split เก็บ checkpoint กับ training loss แล้วคำนวณค่าหลังปรับช่วงบน test split เดิม
3. ตรวจ `metrics.json`, `training_losses.json`, `settings.json` และคำตอบดิบใน run directory รายงานผลทั้งสี่แบบจาก evaluation grid เดียวกัน (ค่าเริ่มต้น 10 Hz) จดเวลา inference แยกตามโมเดลและจำนวน query ต่อคลิป หากวัด peak VRAM ให้ระบุวิธีวัด

## 5. เขียนรายงานสั้น

สร้าง `tas_runs/<run>/report.md` และใส่:

- **การตั้งค่า** ระบุ commit, checkpoint/revision ถ้าทราบ, dataset และจำนวนคลิปต่อ split, label list หรือไฟล์อ้างอิง, FPS ที่ป้อนและที่ใช้วัด, epochs และฮาร์ดแวร์
- **ผลทดสอบ** ตารางสี่แถว ได้แก่ Qwen3.5, Qwen3.5 + refiner, TimeLens2-4B, TimeLens2-4B + refiner พร้อม Frame Accuracy, Edit, F1@10/25/50 และ GT_best_mTIoU
- **ตัวอย่าง** เปรียบเทียบเฉลยกับผลทำนายอย่างน้อยสองช่วง โดยยกกรณีที่ผิด เช่น label ผิด ขอบเวลาเหลื่อม หรือพลาด action ที่เกิดซ้ำ
- **ข้อสรุปของรอบนี้** ระบุ refiner ช่วยหรือทำให้ผลตกลงเท่าไรบน test อธิบายสิ่งที่ยังสรุปไม่ได้ และชี้ path ของหลักฐาน ถ้ารันบางช่องไม่ได้ ให้ใส่ N/A กับเหตุผล

เมื่อส่งงาน ให้ส่งลิงก์หรือ path ของรายงานและ run directory พร้อมบอกชัดว่าเป็นผลสังเคราะห์หรือผลจากวิดีโอจริง โฟลเดอร์ผลลัพธ์ถูก Git ignore หากต้องส่งข้ามเครื่องให้แนบ report และ metrics แยกตามช่องทางที่ตกลงกัน
