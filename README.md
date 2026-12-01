# Fixed-label Temporal Action Segmentation

เปรียบเทียบ Qwen3.5-4B + temporal refiner ตามแนว ASRF กับ TimeLens2-4B บนชุด action label และคลิปทดสอบเดียวกัน

**สำหรับ Codex บน RTX 4090** เริ่มจาก [instruction.md](instruction.md) ซึ่งมีขั้นตอนรันและเกณฑ์ส่งงาน อ่าน [inspiration.md](inspiration.md) เพื่อเข้าใจที่มาและขอบเขตของการเทียบ แล้วเปิด [notebook ทดลอง](qwen_asrf_vs_timelens2.ipynb)

สถานะก่อนส่งต่อ มีผล smoke test บน CPU สำหรับชุดสังเคราะห์และ refiner 5 epochs ด้วย label จำลองเป็นอินพุต ยังไม่มีผล inference จากโมเดลจริงหรือคะแนนจากชุดข้อมูลจริง

## Notebook เดิมสำหรับฟุตบอลและ SAM 3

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

## Fixed-label TAS pilot for RTX 4090

Install CUDA-enabled PyTorch and its matching torchvision first, and make sure `ffmpeg` with libx264 is available. From the repository root:

```bash
python -m pip install -r requirements-tas.txt
jupyter lab qwen_asrf_vs_timelens2.ipynb
```

Run the notebook from top to bottom. The download cell populates the local Hugging Face cache, and inference uses one checkpoint on the GPU at a time. Raw generations and decoded predictions are saved under `tas_runs/pilot/`, along with test metrics, training losses and refiner checkpoints. Changing `ROOT` keeps experimental runs separate.

- **Qwen3.5-4B** returns time spans and one label from the shared vocabulary per segment.
- **TimeLens2-4B** searches each foreground label separately, requesting every occurrence or an empty list. A deterministic rule gives overlapping spans to the interval with the nearest normalized center, with ties resolved by label order. Uncovered frames become background.
- **+refiner** trains the same small ASRF-inspired temporal CNN separately on each VLM's predicted labels. The two heads learn labels and boundaries. Five epochs update only the refiner on CPU. This is an adaptation of the ASRF idea, distinct from reproducing the published ASRF model and its reported benchmark scores.

The default generates six synthetic MP4s with exact annotations, four train and two test. Use them to check execution. For a real pilot, set `MANIFEST` to your annotated clips (maximum 60 s per clip). Use distinct source videos or participants across splits before cutting them into clips. Annotation entries are clip-relative, sorted and non-overlapping. Unannotated intervals are background. Example:

```json
{
  "labels": ["background", "pick_up_screwdriver", "tighten_screw"],
  "videos": [
    {"id":"train_01","video":"train_01.mp4","split":"train","duration":24,
     "segments":[[2,4,"pick_up_screwdriver"],[4,12,"tighten_screw"]]},
    {"id":"test_01","video":"test_01.mp4","split":"test","duration":24,
     "segments":[[3,5,"pick_up_screwdriver"],[6,14,"tighten_screw"]]}
  ]
}
```

The evaluator uses a shared 10 Hz grid by default. Frame accuracy includes background. Edit and segmental F1@10/25/50 exclude background. `GT_best_mTIoU` averages each ground-truth action's best same-label temporal IoU, assigning zero to misses. Extra predictions are penalized by F1. This mTIoU describes dense TAS output and uses a different protocol from the query-level mIoU in TimeLens2. Review the raw predictions and report the actual evaluation grid, splits and preparation with any scores.

References: [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B), [TimeLens2-4B](https://huggingface.co/MCG-NJU/TimeLens2-4B), [ASRF](https://github.com/yiskw713/asrf).
