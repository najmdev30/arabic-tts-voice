# التدريب على Kaggle

1. ارفع داتا `data/processed/` (بعد التجهيز) كـ **Kaggle Dataset** خاص.
2. افتح Notebook جديد، وفعّل **GPU** من Settings → Accelerator.
3. اسحب الكود من GitHub (`git clone https://github.com/<user>/arabic-tts-voice`) أو ارفع الـ repo.
4. شغّل خطوات الـ fine-tuning (هتتضاف بعد التحقق من سكريبت التدريب الرسمي).
5. اضغط **Save & Run All (Commit)**. التدريب بيشتغل في الخلفية من غير ما تفضل فاتح الصفحة.
6. نزّل الـ checkpoint من Output، وخزّنه خارج الـ repo (الـ `.gitignore` بيمنع رفع ملفات `.ckpt` و`.onnx`).

> حد GPU الأسبوعي على Kaggle بيتغير، شوف الحد الحالي في إعدادات حسابك قبل ما تبدأ تدريب طويل.
