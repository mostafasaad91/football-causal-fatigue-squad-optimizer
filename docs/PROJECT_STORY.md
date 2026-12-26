# Project Story (EN & AR) — Causal Tactical Substitutions, Fatigue Decay & MILP Squad Optimizer

## English Executive Summary
Managers routinely make substitutions based on intuition, yet evaluating whether an early substitution *causes* a performance surge is heavily confounded by game state (trailing teams make earlier subs). Using **149 official StatsBomb matches** (`1,312` substitutions, `4,289` player stints), this project unites three advanced disciplines:
1. **Sports Science Fatigue Decay:** Natural cubic spline OLS shows match pressing intensity decays **-22.75%** from opening 0–15' to closing 75–90', while fresh substitutes (`first 15 min on pitch`) generate **+63.1% higher pressing rates (`p = 2.26e-39`)** than fatigued starters during the exact same `60'–90'` window.
2. **Causal Inference (`PSM-DiD` + `IPW`):** Matching `231` proactive early-sub team-matches (`46'–68'`) on pre-55' score diff, xG diff, field tilt, pressing, shots, yellow cards, and opponent sub status isolates a statistically significant causal surge of **+5.20 pressures/30m**, **+25.76 final-third actions/30m**, and **+6.88% field tilt (`p = 0.002`)**.
3. **Operations Research (`SciPy HiGHS MILP`):** Solves exact 0-1 Integer Linear Programs over `358` real outfield players to construct mathematically optimal `4-3-3`, `3-4-2-1`, and `4-2-3-1` Starting XIs plus an 18-point Attack-vs-Defense Pareto Frontier.

---

## الملخص التنفيذي بالعربية
يجمع هذا المشروع المتقدم بين **علوم الرياضة (Sports Science)**، و**الاستدلال السببي (Causal Inference)**، و**بحوث العمليات والبرمجة الخطية الصحيحة (MILP)** على **149 مباراة رسمية من StatsBomb** (`1,312` تبديل حقيقي و`4,289` فترة مشاركة للاعبين):
- **هبوط اللياقة والإجهاد:** أثبتت منحنيات Natural Cubic Splines انخفاض ضغط الفرق بنسبة **-22.75%** في آخر ربع ساعة مقارنة بأول ربع ساعة، بينما يرفع البدلاء الجدد معدل الضغط بنسبة **+63.1%** (`p = 2.26e-39`) ويزيدون معدل `xG` بنسبة **+56.9%** مقارنة باللاعبين الأساسيين المرهقين في نفس توقيت المباراة (`60'–90'`).
- **الأثر السببي للتبديلات المبكرة (`PSM-DiD` + `IPW`):** بعد مطابقة `231` حالة فريق بناءً على حالة المباراة قبل الدقيقة 55 (النتيجة، فارق `xG`، السيطرة الهجومية، الإنذارات)، تسببت التبديلات التكتيكية المبكرة (`46'–68'`) في زيادة سببية قدرها **+5.20 ضغطة/30د** و**+6.88% سيطرة في الثلث الهجومي (`Field Tilt`)**.
- **تحسين التشكيل بالبرمجة الخطية (`HiGHS 0-1 MILP`):** صياغة مسألة برمجة خطية صحيحة لاختيار التشكيل الأمثل رياضياً لـ 3 خطط (`4-3-3` و`3-4-2-1` و`4-2-3-1`) من بين `358` لاعب حقيقي مع قيود صارمة (حد أقصى لاعبين من نفس الفريق، دقة تمرير جماعية ≥78%، وموثوقية دقائق ≥420 دقيقة)، ورسم منحنى كفاءة باريتو (`Pareto Frontier`) بين الهجوم والدفاع.
