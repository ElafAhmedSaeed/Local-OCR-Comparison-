# تطبيق مقارنة أربعة محركات OCR

هذا مشروع Streamlit بسيط يقارن:

1. Tesseract
2. PaddleOCR
3. EasyOCR
4. Surya OCR

يدعم رفع الصور وملفات PDF. عند رفع PDF، تُستخدم الصفحة الأولى فقط حتى تكون المقارنة بسيطة وعادلة.

## 1. إنشاء البيئة

يفضل استخدام Python 3.11:

```powershell
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
```

## 2. تثبيت المكتبات

```powershell
pip install -r requirements.txt
```

### ملاحظة PyTorch

EasyOCR وSurya يعتمدان على PyTorch. عند الرغبة باستخدام NVIDIA GPU، ثبّت إصدار
PyTorch المتوافق مع CUDA من موقع PyTorch الرسمي قبل تثبيت requirements.

إن كان PyTorch موجوداً مسبقاً داخل البيئة، اتركه كما هو.

## 3. تثبيت Tesseract على Windows

يجب تثبيت برنامج Tesseract نفسه، وليس pytesseract فقط.

بعد التثبيت تأكد من وجود الملف:

```text
C:\Program Files\Tesseract-OCR\tesseract.exe
```

ويجب أن يتوفر ملف اللغة العربية:

```text
C:\Program Files\Tesseract-OCR\tessdata\ara.traineddata
```

يمكن كتابة مسار `tesseract.exe` داخل واجهة البرنامج إن لم يكن مضافاً إلى PATH.

## 4. تشغيل التطبيق

```powershell
streamlit run app.py
```

سيفتح التطبيق في المتصفح عادة على:

```text
http://localhost:8501
```

## ملاحظة مهمة عن Surya

المشروع يثبت:

```text
surya-ocr==0.17.1
```

لأن هذا الإصدار يعمل مباشرة من Python عبر PyTorch، وهو أبسط لهذه المقارنة المحلية.
الإصدارات الأحدث من Surya 2 غيّرت الواجهة وتحتاج إلى inference backend إضافي.

مع بطاقة رسوميات ذات ذاكرة محدودة، خفّضنا batch sizes داخل app.py لتقليل احتمال
نفاد ذاكرة GPU. أول تشغيل لكل محرك قد يستغرق وقتاً أطول بسبب تنزيل النماذج وتحميلها.
