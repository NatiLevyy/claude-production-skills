# Deep Learning Environment Setup & Verification

## When to Use
Use when:
- מתחילים פרויקט חדש במחשב לא מוכר.
- נתקלים בביצועים איטיים וחושדים שה-GPU לא מנוצל.
- צריך לוודא תאימות גרסאות (CUDA vs Driver) לפני התקנת ספריות כבדות.

Don't use when:
- עובדים בסביבת ענן מנוהלת מלאה (כגון Google Colab ברירת מחדל) ללא יכולת לשנות דרייברים (אם כי סקריפט הבדיקה עדיין רלוונטי).

## Decision Logic
```
Problem: בחירת תשתית (Framework) והתקנה
├─ If [Goal = Academic Research/New SOTA] → בחר PyTorch (מוביל בפרסומים אקדמיים מאז 2018).
├─ If [Hardware = NVIDIA GPU] → חובה להתקין גרסת CUDA תואמת לדרייבר.
└─ If [Hardware = Integrated Graphics/CPU only] → התקן גרסת CPU (צפה לביצועים איטיים משמעותית).
```

**שיקולים נוספים לבחירת Framework:**
- **Deployment (פריסה):** האם הכלי תומך בקלות בהעברת המודל לייצור?
- **Expansion (הרחבה):** האם קל לשלב ספריות צד-שלישי?
- **Support for Architectures:** האם הכלי תומך במבני רשתות עדכניים ומגוונים?

## Implementation Steps
1. **זיהוי חומרה פיזית (Windows):** הרץ `dxdiag.exe`, לך לטאב `Display 2` (קריטי!). Display 1 לעיתים מציג את הכרטיס המובנה (Intel Integrated). חובה ללחוץ על Display 2 כדי למצוא את כרטיס ה-NVIDIA הייעודי.
2. **בדיקת דרייבר:** הרץ `nvidia-smi` בטרמינל. בדוק את ה-`CUDA Version` בפינה הימנית עליונה – זה הרף העליון שלך.
3. **התקנת PyTorch:** בחר באתר הרשמי את הקונפיגורציה (למשל: Windows → Pip → Python → CUDA 12.8) והרץ את הפקודה.
4. **אימות בקוד:** הרץ את הסקריפט המצורף כדי לוודא ש-PyTorch "רואה" את הכרטיס.

## Code Template

סקריפט בדיקה מלא (System & GPU Health Check):

```python
import torch, sys, psutil, platform

print("=" * 60, "SYSTEM INFORMATION", "=" * 60)

# Python and PyTorch info
print(f"Python Version: {sys.version.split()[0]}")
print(f"PyTorch Version: {torch.__version__}")
print(f"Platform: {platform.system()} {platform.release()}")
print()

print("=" * 60, "CPU INFORMATION", "=" * 60)

print(f"Processor: {platform.processor()}")
print(f"Physical Cores: {psutil.cpu_count(logical=False)}")
print(f"Logical Cores: {psutil.cpu_count(logical=True)}")
print(f"CPU Usage: {psutil.cpu_percent(interval=1)}%")
print()

print("=" * 60, "MEMORY INFORMATION", "=" * 60)
mem = psutil.virtual_memory()
print(f"Total RAM: {mem.total/1024**3:.2f} GB")
print(f"Available RAM: {mem.available/1024**3:.2f} GB")
print(f"Used RAM: {mem.used/1024**3:.2f} GB")
print(f"Memory Usage: {mem.percent:.1f}%")
print()

print("=" * 60, "GPU INFORMATION", "=" * 60)

if torch.cuda.is_available():
    print(f"CUDA Available: Yes")
    print(f"Number of GPUs: {torch.cuda.device_count()}")
    print()

    for device_id in range(torch.cuda.device_count()):
        device_capability = torch.cuda.get_device_capability(device_id)
        device_name = torch.cuda.get_device_name(device_id)
        device_properties = torch.cuda.get_device_properties(device_id)
        device_memory = device_properties.total_memory

        print(f"GPU #{device_id + 1}:")
        print(f"   Name: {device_name}")
        print(f"   Compute Capability: {device_capability[0]}.{device_capability[1]}")
        print(f"   Total Memory: {device_memory / 1024**3:.2f} GB")
        print(f"   Multiprocessors: {device_properties.multi_processor_count}")
        print(f"   Max Threads per processor: {device_properties.max_threads_per_multi_processor}")

        # Memory usage - CRITICAL: Clear cache for accurate reading!
        torch.cuda.empty_cache()
        allocated = torch.cuda.memory_allocated(device_id) / 1024**3
        reserved = torch.cuda.memory_reserved(device_id) / 1024**3
        print(f"   Memory Allocated: {allocated:.2f} GB")
        print(f"   Memory Reserved: {reserved:.2f} GB")
        print()
else:
    print("CUDA Available: No")
    print("GPU acceleration not available - Training will be SLOW!")

print("=" * 60)
```

**Expected Output (Google Colab with GPU):**
```
GPU #1:
   Name: Tesla T4
   Compute Capability: 7.5
   Total Memory: 14.74 GB
   Multiprocessors: 40
   Max Threads per processor: 1024
```

## Key Parameters
| Parameter | Values | When to Change |
|-----------|--------|----------------|
| `logical` (psutil) | `False` / `True` | השתמש ב-`False` כדי להבין כמה ליבות חזקות יש לאימון, `True` עבור Threads כלליים. |
| `Compute Platform` | `CUDA 11.8` / `12.x` / `CPU` | חייב להיות קטן או שווה לגרסה שמוצגת ב-`nvidia-smi`. |
| `device_id` | `0`, `1`, ... | כשעובדים עם Multi-GPU, יש לבחור את ה-ID הספציפי לולאה. |

## Troubleshooting
Problem: `CUDA Available: No` בקוד, למרות שיש כרטיס מסך.
→ Cause: התקנת גרסת PyTorch של CPU (ברירת מחדל לפעמים) או דרייבר לא מעודכן.
→ Fix: הרץ `pip uninstall torch` ואז התקן מחדש עם הפקודה הספציפית ל-CUDA מאתר PyTorch.

Problem: שגיאת "Out of Memory" (OOM) מדומיין, למרות שה-GPU נראה פנוי.
→ Cause: זיכרון "שמור" (Reserved) שלא שוחרר מהרצה קודמת.
→ Fix: הרץ `torch.cuda.empty_cache()` לפני בדיקת הזיכרון או תחילת האימון.

## Optimization Tricks
- **Clear Cache:** השתמש ב-`torch.cuda.empty_cache()` לפני מדידת זיכרון פנוי כדי לקבל תמונת מצב אמיתית של `allocated` מול `reserved`.
- **Parallelism Check:** בדוק את `multi_processor_count`. כרטיס עם יותר Multiprocessors ייתן ביצועים עדיפים משמעותית במקביליות, גם אם כמות הזיכרון (VRAM) זהה.

## Critical Pitfalls
⚠️ **טעות 1: הסתמכות על Logical Cores.**
למה קורה: המערכת מדווחת על מספר כפול של ליבות (Hyper-threading).
איך להימנע: בדוק תמיד `psutil.cpu_count(logical=False)` כדי לדעת כמה כוח חישוב פיזי אמיתי יש לך לטעינת נתונים.

⚠️ **טעות 2: התעלמות מגרסת הדרייבר.**
למה קורה: מנסים להתקין את ה-CUDA הכי חדש (למשל 12.8) על דרייבר ישן.
איך להימנע: בדוק קודם `nvidia-smi`. הדרייבר קובע את החסם העליון.

## vs Alternatives
| This (PyTorch) | Alternative (TensorFlow/Keras) | Prefer This When | Prefer Alt When |
|----------------|--------------------------------|------------------|-----------------|
| PyTorch | TensorFlow | מחקר, אקדמיה, גמישות, פרויקטים חדשים | מערכות Production ותיקות (Legacy), דרישות תעשייתיות ספציפיות |

## Real Example from Course
**Scenario:** בדיקת חומרה ב-Google Colab או שרת מרוחק.
→ **Approach:** הרצת סקריפט הבדיקה.
→ **Result:** הפלט מראה `Tesla T4`, עם `Compute Capability 7.5` ו-`40 Multiprocessors`.
→ **Lesson:** השם של הכרטיס לא מספיק. ה-Compute Capability קובע באילו פיצ'רים מתקדמים של CUDA ניתן להשתמש.

## Quick Checklist
□ הרצת `dxdiag` (Windows) או בדיקת מפרט לוודא GPU ייעודי.
□ עדכון דרייבר NVIDIA לגרסה האחרונה.
□ הרצת `nvidia-smi` לאימות גרסת CUDA נתמכת.
□ התקנת PyTorch עם CUDA מתאים.
□ הרצת סקריפט ה-Verification וקבלת `CUDA Available: Yes`.

---

## Cross-References

- **Memory management** (GPU OOM, cache clearing) → See [memory_management.md](memory_management.md)
- **Debugging tips** (common PyTorch errors) → See [debugging_tips.md](debugging_tips.md)
- **Training patterns** (device handling in training loops) → See [training_patterns.md](training_patterns.md)
- **Code templates** (standard model setup) → See [code_templates.md](code_templates.md)
