# Temporal and object segmentation experiment

ทดลองแบ่งช่วงเหตุการณ์ฟุตบอลด้วย Qwen3.5 และแยก/ติดตามวัตถุด้วย SAM 3 จาก Jupyter notebook เดียวกัน ออกแบบเป็นจุดเริ่มต้นสำหรับ NVIDIA RTX 4090 (24 GB) แต่ **ยังไม่ได้ทดสอบ inference ของโมเดลทั้งสองตัวบน GPU** จึงอาจต้องแก้ dependencies หรือลดการใช้หน่วยความจำเมื่อรันจริง

## สิ่งที่ pipeline ทำ

1. ดาวน์โหลดคลิปเหตุการณ์ประตู 5 คลิปและรวมเป็นคลิปยาวประมาณ 5:26 นาที คลิปมาจากหลายแมตช์ ไม่ใช่ไฮไลต์การแข่งขันเดียว
2. Qwen3.5-4B รับวิดีโอผ่าน video processor โดยแบ่งทีละ 60 วินาทีและสุ่ม 1 FPS แล้วเขียนคำบรรยายและ timestamp โดยประมาณ
3. นำคำค้นที่ Qwen เสนอไปให้ `facebook/sam3` สร้าง mask และติดตามวัตถุ โดยค่าเริ่มต้นประมวลผล **15 วินาทีแรก** ที่ 2 FPS เพื่อตรวจผลก่อน

Qwen ใช้ข้อมูลภาพอย่างเดียว ไม่มีการวิเคราะห์เสียง SAM 3 ในที่นี้เป็น checkpoint ทางการ ไม่ใช่รุ่นเล็ก ขอบ mask อยู่บนภาพที่ย่อและ ID อาจสลับหรือไม่ต่อเนื่องเมื่อมีการตัดภาพ Qwen อาจพลาดเหตุการณ์ที่เกิดระหว่างเฟรม ตัวอย่างนี้ยังไม่มีการวัดความแม่นยำกับ ground truth

## เตรียมเครื่อง

- Python 3.10+ และ Jupyter, NVIDIA driver และ PyTorch ที่ใช้ CUDA ได้ (ติดตั้ง PyTorch ให้ตรงกับเครื่องก่อน)
- `ffmpeg` ที่รองรับ H.264 (`libx264`) และการเชื่อมต่ออินเทอร์เน็ตสำหรับดาวน์โหลดโมเดล/ตัวอย่าง
- ขอสิทธิ์และยอมรับเงื่อนไข [facebook/sam3](https://huggingface.co/facebook/sam3) จากนั้นล็อกอินด้วย `hf auth login` ในเครื่องที่รัน ห้ามใส่ token ใน notebook หรือ commit ลง Git
- RTX 4090 24 GB เป็นจุดเริ่มต้น ไม่รับประกันว่าจะพอสำหรับทุกคลิป โดยเฉพาะถ้ามีผู้เล่นจำนวนมาก

จาก root ของ repo:

```bash
python scripts/download_sample.py
jupyter lab qwen35_sam3_video_segmentation.ipynb
```

รัน notebook ตามลำดับ เซลล์แรกติดตั้ง dependencies; ตรวจว่า kernel ใช้ PyTorch ที่มองเห็น CUDA แล้ว restart kernel หาก notebook แจ้งให้ทำ ตั้ง `VIDEO_PATH` หากใช้ไฟล์อื่น (ค่าเริ่มต้นคือ `data/soccer_highlights.mp4` จาก root ของ repo)

ถ้าเรียกจาก Colab ให้อัปโหลด notebook และวิดีโอ หรือดาวน์โหลดคลิปใน runtime แล้วตั้ง `VIDEO_PATH` ให้ตรง ค่า FPS และระยะเวลาปรับได้ในเซลล์ตั้งค่า เริ่มด้วยช่วงสั้นก่อนและเพิ่ม `SAM_DURATION_SEC` เมื่อหน่วยความจำเพียงพอ Notebook ประมวลผล SAM ในหน่วยความจำ จึงไม่แนะนำให้ตั้งทั้ง 5 นาทีทันที

## ผลลัพธ์

ใน `video_segmentation_output/` มี `events.json`, `events.csv`, คำตอบดิบของ Qwen แยกตามช่วง, `sam_prompt.txt`, `frame_times.csv`, `mask_index.csv`, mask PNG แยกเฟรม/ID และ `overlay.mp4` ตัววิดีโอ overlay ไม่มีเสียงและมีเฉพาะเฟรมที่สุ่ม หากรันซ้ำใน output directory เดิม ไฟล์เก่าบางส่วนอาจยังคงอยู่ ควรเปลี่ยน `OUTPUT_DIR` สำหรับแต่ละรอบ

## ที่มาและสิทธิ์การใช้งานตัวอย่าง

ชุดข้อมูล [Infactory soccer-events](https://huggingface.co/datasets/infactory-ai/soccer-events) ระบุว่าใช้ได้สำหรับการวิจัยที่ไม่ใช่เชิงพาณิชย์ โปรดตรวจเงื่อนไขของเจ้าของข้อมูลก่อนใช้ ไฟล์วิดีโอไม่ได้รวมอยู่ใน repo; `data/source_metadata.csv` บันทึกที่มาของคลิป ป้ายกำกับต้นทางสร้างด้วยโมเดล ไม่ใช่ ground truth ที่ยืนยันด้วยคน

แหล่งอ้างอิง: [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B), [SAM 3 Video API](https://huggingface.co/docs/transformers/v5.3.0/en/model_doc/sam3_video), [SAM 3 repository](https://github.com/facebookresearch/sam3).
