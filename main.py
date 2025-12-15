import pandas as pd
import numpy as np
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import LabelEncoder

# ==========================================
# 1. LOAD DATA & TRAIN MODEL
# ==========================================

# Load the dataset from the separate CSV file
try:
    df = pd.read_csv('heart.csv')
except FileNotFoundError:
    print("Error: 'heart.csv' not found. Please create the file with your data.")
    exit()

# Features based on your dataset
features_list = ['Age', 'Sex', 'ChestPainType', 'RestingBP', 'Cholesterol', 'FastingBS', 'RestingECG', 'MaxHR', 'ExerciseAngina', 'Oldpeak', 'ST_Slope']
target = 'HeartDisease'

# Encode Categorical Data
encoders = {}
categorical_columns = ['Sex', 'ChestPainType', 'RestingECG', 'ExerciseAngina', 'ST_Slope']

for col in categorical_columns:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    encoders[col] = le

X = df[features_list]
y = df[target]

# Train Naive Bayes Model
model = GaussianNB()
model.fit(X, y)
print("Naive Bayes Model Trained Successfully on heart.csv!")

# ==========================================
# 2. HTML INTERFACE (Arabic Dark Theme)
# ==========================================
html_content = """

<!doctype html>
<html lang="ar" dir="rtl">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>تحليل احتمالية مرض القلب</title>

  <style>
    :root{
      --bg:#0b1220;
      --muted:#94a3b8;
      --text:#e2e8f0;
      --border:rgba(148,163,184,.18);
      --shadow: 0 20px 50px rgba(0,0,0,.35);

      --primary:#38bdf8;
      --primary2:#60a5fa;

      --safe-bg: rgba(34,197,94,.12);
      --safe-bd: rgba(34,197,94,.35);
      --risk-bg: rgba(239,68,68,.12);
      --risk-bd: rgba(239,68,68,.35);
      --warn-bg: rgba(245,158,11,.12);
      --warn-bd: rgba(245,158,11,.35);
    }

    *{box-sizing:border-box}
    html,body{height:100%}
    body{
      margin:0;
      font-family: ui-sans-serif, system-ui, -apple-system, "Segoe UI", Tahoma, Arial;
      background:
        radial-gradient(800px 500px at 10% 10%, rgba(56,189,248,.18), transparent 60%),
        radial-gradient(700px 450px at 90% 15%, rgba(34,197,94,.16), transparent 60%),
        var(--bg);
      color:var(--text);
    }

    .wrapper{
      width:min(1100px, 92%);
      margin: clamp(18px, 4vw, 40px) auto;
      display:grid;
      grid-template-columns: 1.25fr .75fr;
      gap:16px;
    }
    @media (max-width: 900px){ .wrapper{grid-template-columns:1fr} }

    .card{
      background: linear-gradient(180deg, rgba(255,255,255,.03), rgba(255,255,255,.01));
      border:1px solid var(--border);
      border-radius:16px;
      box-shadow: var(--shadow);
      padding:18px;
      backdrop-filter: blur(10px);
    }

    .title{
      display:flex;
      align-items:center;
      justify-content:space-between;
      gap:12px;
      margin-bottom:6px;
    }
    h1{margin:0; font-size:1.25rem}
    .badge{
      font-size:.8rem;
      color:var(--muted);
      border:1px solid var(--border);
      padding:6px 10px;
      border-radius:999px;
      background: rgba(15,23,42,.35);
      white-space:nowrap;
    }
    .sub{
      color:var(--muted);
      font-size:.95rem;
      margin-bottom:16px;
      line-height:1.6;
    }

    .form-grid{
      display:grid;
      grid-template-columns: repeat(2, minmax(0,1fr));
      gap:12px;
    }
    @media (max-width: 700px){ .form-grid{grid-template-columns:1fr} }

    .field{display:flex; flex-direction:column; gap:8px}
    label{font-size:.9rem; color:var(--muted)}

    input, select{
      width:100%;
      padding:12px 12px;
      border-radius:12px;
      border:1px solid var(--border);
      background: rgba(15,23,42,.75);
      color:var(--text);
      outline:none;
      transition: .2s ease;
    }
    input::placeholder{color: rgba(148,163,184,.55)}
    input:focus, select:focus{
      border-color: rgba(56,189,248,.7);
      box-shadow: 0 0 0 4px rgba(56,189,248,.15);
    }

    select{
      appearance:none;
      background-image:
        linear-gradient(45deg, transparent 50%, rgba(226,232,240,.9) 50%),
        linear-gradient(135deg, rgba(226,232,240,.9) 50%, transparent 50%);
      background-position: calc(1.2rem) 50%, calc(1rem) 50%;
      background-size: 6px 6px, 6px 6px;
      background-repeat:no-repeat;
      padding-left: 2.2rem;
    }

    .error{
      display:none;
      font-size:.82rem;
      color:#fca5a5;
      margin-top:2px;
    }
    .invalid input, .invalid select{
      border-color: rgba(239,68,68,.6);
      box-shadow: 0 0 0 4px rgba(239,68,68,.12);
    }
    .invalid .error{display:block}

    #btn{
      width:100%;
      margin-top:14px;
      padding:12px 14px;
      border:0;
      border-radius:14px;
      color:#07111f;
      font-weight:800;
      cursor:pointer;
      background: linear-gradient(90deg, var(--primary), var(--primary2));
      box-shadow: 0 12px 30px rgba(56,189,248,.18);
      transition: .2s ease;
      display:flex;
      align-items:center;
      justify-content:center;
      gap:10px;
    }
    #btn:hover{transform: translateY(-1px); filter: brightness(1.04)}
    #btn:active{transform: translateY(0px)}
    #btn:disabled{opacity:.65; cursor:not-allowed; transform:none}

    .spinner{


width:18px; height:18px;
      border-radius:999px;
      border:2px solid rgba(7,17,31,.35);
      border-top-color: rgba(7,17,31,.95);
      animation: spin .8s linear infinite;
      display:none;
    }
    @keyframes spin{to{transform:rotate(360deg)}}
    #btn.loading .spinner{display:inline-block}

    .result-head{
      margin:0 0 10px;
      font-size:1.05rem;
      color:#94a3b8;
    }

    #default-msg{
      color: var(--muted);
      text-align:center;
      padding:14px;
      border:1px dashed var(--border);
      border-radius:14px;
      background: rgba(15,23,42,.35);
      margin-top:10px;
    }

    .result-box{
      display:none;
      margin-top:10px;
      padding:14px;
      border-radius:16px;
      border:1px solid var(--border);
      background: rgba(15,23,42,.35);
    }

    .result-box.safe{ background: var(--safe-bg); border-color: var(--safe-bd); }
    .result-box.risk{ background: var(--risk-bg); border-color: var(--risk-bd); }
    .result-box.warn{ background: var(--warn-bg); border-color: var(--warn-bd); }

    .result-title{
      font-weight:900;
      font-size:1.15rem;
      margin-bottom:4px;
    }

    .big-percent{
      font-size:2.4rem;
      font-weight:900;
      letter-spacing:.5px;
      margin:8px 0 6px;
    }

    .result-desc{
      font-size:.92rem;
      opacity:.95;
      line-height:1.6;
      color:rgba(226,232,240,.92);
      word-break: break-word;
    }

    .note{
      margin-top:12px;
      font-size:.82rem;
      color:rgba(148,163,184,.85);
      line-height:1.6;
    }
  </style>
</head>

<body>
  <div class="wrapper">

    <!-- FORM SIDE -->
    <div class="card">
      <div class="title">
        <h1>تحليل احتمالية مرض القلب</h1>
        <div class="badge">واجهة احترافية RTL</div>
      </div>
      <div class="sub">أدخل البيانات الطبية بدقة ثم اضغط “تحليل البيانات”. ستظهر النتيجة في البطاقة الأخرى.</div>

      <form id="form" novalidate>
        <div class="form-grid">

          <div class="field" id="f-age">
            <label for="age">العمر (Age)</label>
            <input id="age" type="number" min="1" max="120" placeholder="مثال: 45" required />
            <div class="error">الرجاء إدخال عمر صحيح.</div>
          </div>

          <div class="field" id="f-sex">
            <label for="sex">الجنس (Sex)</label>
            <select id="sex" required>
              <option value="" selected disabled>اختر</option>
              <option value="M">ذكر (Male)</option>
              <option value="F">أنثى (Female)</option>
            </select>
            <div class="error">الرجاء اختيار الجنس.</div>
          </div>

          <div class="field" id="f-cp">
            <label for="cp">نوع ألم الصدر (ChestPainType)</label>
            <select id="cp" required>
              <option value="" selected disabled>اختر</option>
              <option value="TA">TA</option>
              <option value="ATA">ATA</option>
              <option value="NAP">NAP</option>
              <option value="ASY">ASY</option>
            </select>
            <div class="error">الرجاء اختيار نوع ألم الصدر.</div>
          </div>

          <div class="field" id="f-bp">
            <label for="bp">ضغط الدم أثناء الراحة (RestingBP)</label>
            <input id="bp" type="number" min="1" placeholder="مثال: 120" required />
            <div class="error">الرجاء إدخال قيمة ضغط صحيحة.</div>
          </div>

          <div class="field" id="f-chol">
            <label for="chol">الكوليسترول (Cholesterol)</label>
            <input id="chol" type="number" min="0" placeholder="مثال: 200" required />
            <div class="error">الرجاء إدخال قيمة كوليسترول صحيحة.</div>
          </div>

          <div class="field" id="f-fbs">
            <label for="fbs">سكر صائم (FastingBS)</label>
            <select id="fbs" required>
              <option value="" selected disabled>اختر</option>
              <option value="0">0 (≤ 120)</option>
              <option value="1">1 (&gt; 120)</option>
            </select>
            <div class="error">الرجاء اختيار القيمة.</div>


</div>

          <div class="field" id="f-ecg">
            <label for="ecg">تخطيط القلب (RestingECG)</label>
            <select id="ecg" required>
              <option value="" selected disabled>اختر</option>
              <option value="Normal">Normal</option>
              <option value="ST">ST</option>
              <option value="LVH">LVH</option>
            </select>
            <div class="error">الرجاء اختيار نوع التخطيط.</div>
          </div>

          <div class="field" id="f-maxhr">
            <label for="maxhr">أقصى نبض (MaxHR)</label>
            <input id="maxhr" type="number" min="1" placeholder="مثال: 150" required />
            <div class="error">الرجاء إدخال نبض صحيح.</div>
          </div>

          <div class="field" id="f-exang">
            <label for="exang">ذبحة مع الجهد (ExerciseAngina)</label>
            <select id="exang" required>
              <option value="" selected disabled>اختر</option>
              <option value="N">لا (No)</option>
              <option value="Y">نعم (Yes)</option>
            </select>
            <div class="error">الرجاء اختيار القيمة.</div>
          </div>

          <div class="field" id="f-oldpeak">
            <label for="oldpeak">Oldpeak</label>
            <input id="oldpeak" type="number" step="0.1" placeholder="مثال: 1.2" required />
            <div class="error">الرجاء إدخال قيمة صحيحة (0.0 إلى 10.0).</div>
          </div>

          <div class="field" id="f-slope">
            <label for="slope">ميل ST (ST Slope)</label>
            <select id="slope" required>
              <option value="" selected disabled>اختر</option>
              <option value="Flat">Flat (مسطح)</option>
              <option value="Up">Up (صاعد)</option>
              <option value="Down">Down (هابط)</option>
            </select>
            <div class="error">الرجاء اختيار الميل.</div>
          </div>

        </div>

        <button type="submit" id="btn">
          <span class="spinner" aria-hidden="true"></span>
          <span class="btn-text">تحليل البيانات</span>
        </button>

        <div class="note">
          ملاحظة: هذه النتيجة تقديرية بحسب النموذج، وليست بديلاً عن التشخيص الطبي.
        </div>
      </form>
    </div>

    <!-- RESULT SIDE -->
    <div class="card" style="display:flex; flex-direction:column; justify-content:center;">
      <h2 class="result-head">النتيجة</h2>

      <div id="default-msg">بانتظار إدخال البيانات...</div>

      <div id="result-box" class="result-box">
        <div id="result-title" class="result-title"></div>
        <div id="result-percent" class="big-percent"></div>
        <div id="result-desc" class="result-desc"></div>
      </div>
    </div>

  </div>

  <script>
    const form = document.getElementById("form");
    const btn = document.getElementById("btn");
    const btnText = btn.querySelector(".btn-text");

    const defaultMsg = document.getElementById("default-msg");
    const box = document.getElementById("result-box");
    const resultTitle = document.getElementById("result-title");
    const resultPercent = document.getElementById("result-percent");
    const resultDesc = document.getElementById("result-desc");

    function setLoading(isLoading){
      btn.disabled = isLoading;
      btn.classList.toggle("loading", isLoading);
      btnText.textContent = isLoading ? "جاري التحليل…" : "تحليل البيانات";
    }

    function invalidate(fieldId, isInvalid){
      const el = document.getElementById(fieldId);
      if(!el) return;
      el.classList.toggle("invalid", isInvalid);
    }

    function showMessage(type, title, desc, percentText){
      defaultMsg.style.display = "none";
      box.style.display = "block";
      box.className = "result-box " + type;
      resultTitle.textContent = title;
      resultDesc.textContent = desc;
      resultPercent.textContent = percentText ?? "—%";
    }

    function validate(){
      ["f-age","f-sex","f-cp","f-bp","f-chol","f-fbs","f-ecg","f-maxhr","f-exang","f-oldpeak","f-slope"]
        .forEach(id => invalidate(id,false));

      let ok = true;

const age = Number(document.getElementById("age").value);
      if(!Number.isFinite(age)  age < 1  age > 120){ invalidate("f-age",true); ok=false; }

      const sex = document.getElementById("sex").value;
      if(!sex){ invalidate("f-sex",true); ok=false; }

      const cp = document.getElementById("cp").value;
      if(!cp){ invalidate("f-cp",true); ok=false; }

      const bp = Number(document.getElementById("bp").value);
      if(!Number.isFinite(bp) || bp < 1){ invalidate("f-bp",true); ok=false; }

      const chol = Number(document.getElementById("chol").value);
      if(!Number.isFinite(chol) || chol < 0){ invalidate("f-chol",true); ok=false; }

      const fbs = document.getElementById("fbs").value;
      if(fbs !== "0" && fbs !== "1"){ invalidate("f-fbs",true); ok=false; }

      const ecg = document.getElementById("ecg").value;
      if(!ecg){ invalidate("f-ecg",true); ok=false; }

      const maxhr = Number(document.getElementById("maxhr").value);
      if(!Number.isFinite(maxhr) || maxhr < 1){ invalidate("f-maxhr",true); ok=false; }

      const exang = document.getElementById("exang").value;
      if(exang !== "N" && exang !== "Y"){ invalidate("f-exang",true); ok=false; }

      const oldpeakRaw = document.getElementById("oldpeak").value;
      const oldpeak = Number(oldpeakRaw);
      if(oldpeakRaw === ""  !Number.isFinite(oldpeak)  oldpeak < 0 || oldpeak > 10){
        invalidate("f-oldpeak",true); ok=false;
      }

      const slope = document.getElementById("slope").value;
      if(!slope){ invalidate("f-slope",true); ok=false; }

      if(!ok){
        box.style.display = "none";
        defaultMsg.style.display = "block";
        defaultMsg.textContent = "يرجى تصحيح الحقول المميزة باللون الأحمر.";
      }

      return ok;
    }

    form.addEventListener("submit", async (e) => {
      e.preventDefault();
      if(!validate()) return;

      setLoading(true);

      const data = {
        Age: Number(document.getElementById("age").value),
        Sex: document.getElementById("sex").value,
        ChestPainType: document.getElementById("cp").value,
        RestingBP: Number(document.getElementById("bp").value),
        Cholesterol: Number(document.getElementById("chol").value),
        FastingBS: Number(document.getElementById("fbs").value),
        RestingECG: document.getElementById("ecg").value,
        MaxHR: Number(document.getElementById("maxhr").value),
        ExerciseAngina: document.getElementById("exang").value,
        Oldpeak: Number(document.getElementById("oldpeak").value),
        ST_Slope: document.getElementById("slope").value
      };

      try {
        const res = await fetch("/predict", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(data)
        });

        const rawText = await res.text(); // مهم: نقرأ نص أولًا لتفادي فشل res.json()

        if(!res.ok){
          // يظهر لك رسالة واضحة داخل النتيجة بدل ما تختفي
          showMessage(
            "warn",
            "تعذر جلب النتيجة",
            الخادم أعاد خطأ HTTP (${res.status}). محتوى الاستجابة: ${rawText.slice(0, 200)},
            "—%"
          );
          return;
        }

        let json;
        try {
          json = JSON.parse(rawText);
        } catch {
          showMessage(
            "warn",
            "الاستجابة ليست JSON",
            تم استلام نص/HTML بدل JSON. جزء من الاستجابة: ${rawText.slice(0, 240)},
            "—%"
          );
          return;
        }

        // دعم اختلاف أسماء المفاتيح + تحويل النوع
        const prob = Number(json.probability ?? json.proba ?? json.score ?? json.confidence);
        const label = Number(json.label ?? json.prediction ?? json.class ?? json.result);

        const percent = Number.isFinite(prob) ? Math.round(prob * 100) : null;

        // إذا ما وصلنا probability، ما يمنع نعرض label فقط
        const percentText = (percent !== null) ? (percent + "%") : "—%";

        if (label === 1) {
          showMessage(
            "risk",
            "خطر محتمل",


"النموذج يشير إلى احتمالية وجود مؤشرات لمرض القلب. يُفضل مراجعة مختص لإجراء فحوصات إضافية.",
            percentText
          );
        } else if (label === 0) {
          showMessage(
            "safe",
            "سليم (خطر منخفض)",
            "النموذج يشير إلى عدم وجود مؤشرات قوية لمرض القلب وفقاً للمدخلات الحالية.",
            percentText
          );
        } else {
          // ما عرفنا label -> نعرض الاستجابة كاملة للمساعدة
          showMessage(
            "warn",
            "صيغة استجابة غير متوقعة",
            "الرد المستلم: " + JSON.stringify(json),
            percentText
          );
        }

      } catch (err) {
        console.error(err);
        box.style.display = "none";
        defaultMsg.style.display = "block";
        defaultMsg.textContent = "حدث خطأ في الاتصال بالخادم. تأكد من تشغيل الـ API ثم أعد المحاولة.";
        alert("حدث خطأ في الاتصال بالخادم");
      } finally {
        setLoading(false);
      }
    });
  </script>
</body>
</html>
# ==========================================
# 3. FASTAPI BACKEND
# ==========================================
app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class HeartInput(BaseModel):
    Age: int
    Sex: str
    ChestPainType: str
    RestingBP: int
    Cholesterol: int
    FastingBS: int
    RestingECG: str
    MaxHR: int
    ExerciseAngina: str
    Oldpeak: float
    ST_Slope: str

@app.get("/", response_class=HTMLResponse)
def home():
    return html_content

@app.post("/predict")
def predict(data: HeartInput):
    try:
        # Encode categorical inputs using the encoders we trained earlier
        sex_e = encoders['Sex'].transform([data.Sex])[0]
        cp_e = encoders['ChestPainType'].transform([data.ChestPainType])[0]
        ecg_e = encoders['RestingECG'].transform([data.RestingECG])[0]
        ex_e = encoders['ExerciseAngina'].transform([data.ExerciseAngina])[0]
        slope_e = encoders['ST_Slope'].transform([data.ST_Slope])[0]

        # Create input array in exact order of CSV columns
        features = np.array([[
            data.Age,
            sex_e,
            cp_e,
            data.RestingBP,
            data.Cholesterol,
            data.FastingBS,
            ecg_e,
            data.MaxHR,
            ex_e,
            data.Oldpeak,
            slope_e
        ]])

        # Predict
        prediction = model.predict(features)[0]
        prob = model.predict_proba(features)[0][1] # Probability of '1' (Heart Disease)

        return {"label": int(prediction), "probability": float(prob)}
    
    except Exception as e:
        return {"error": str(e)}

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)

