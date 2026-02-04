# Claude Useful Skills - סקילים שימושיים

> אוסף סקילים שימושיים עבור Claude Code CLI

[![Version](https://img.shields.io/badge/version-1.0.0-blue)]()
[![Claude Code](https://img.shields.io/badge/Claude%20Code-compatible-green)]()
[![License](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

## סקירה כללית

רפוזיטורי זה מכיל 5 סקילים שבניתי לעצמי ב Claude Code והחלטתי לשתף. הם עובדים יחד ועוזרים בניהול פרויקטים, תכנון מערכות AI, עבודה עם ML/DL, הנדסת פרומפטים ועיצוב לוגואים.

## הסקילים

| סקיל | תיאור | מתי להשתמש |
|------|-------|------------|
| **gsd-orchestration** | תזמור פיתוח עם הנדסת קונטקסט | פרויקטים > 2 שעות |
| **agent-architect** | בניית מערכות AI עם ראיון מובנה | יצירת מערכות סוכנים |
| **ml-dl-skills** | 17 תת-סקילים ל-ML/DL | כל פרויקט למידת מכונה |
| **prompt-master** | הנדסת פרומפטים מקצועית | צורך בפרומפטים מותאמים |
| **svg-logo-designer** | יצירת לוגואים SVG מקצועיים | זהות מותג, לוגואים |

## התקנה מהירה

### Windows PowerShell

```powershell
# שכפל את הרפוזיטורי
git clone https://github.com/NatiLevyy/claude-useful-skills.git

# הרץ את סקריפט ההתקנה
cd claude-useful-skills
.\scripts\install.ps1
```

### התקנה ידנית

```powershell
# העתק את הסקילים לתיקיית Claude Code
xcopy /E /I "skills\*" "%USERPROFILE%\.claude\skills\"
```

## מפת אינטגרציה

הסקילים מתוכננים לעבוד יחד בצורה חלקה:

```
                    ┌─────────────────┐
                    │  prompt-master  │
                    │  יוצר פרומפטים  │
                    └────────┬────────┘
                             │
                             ▼
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│ svg-logo-design │    │ agent-architect │◄───│ gsd-orchestrat. │
│     לוגואים     │    │  מערכות AI     │    │   תזמור פרויקט  │
└─────────────────┘    └────────┬────────┘    └────────┬────────┘
                                │                      │
                                └──────────┬───────────┘
                                           ▼
                                ┌─────────────────────┐
                                │    ml-dl-skills     │
                                │   17 תת-סקילים     │
                                └─────────────────────┘
```

### נקודות אינטגרציה עיקריות

1. **gsd ↔ agent-architect**: בזמן `gsd discuss` מוצע ראיון ארכיטקטורה
2. **gsd ↔ ml-dl-skills**: זיהוי אוטומטי של פרויקטי ML/DL
3. **prompt-master ↔ agent-architect**: יצירת פרומפטים למערכות סוכנים
4. **prompt-master ↔ gsd**: תהליכי עבודה לפרויקטים מלאים

## דגשים לכל סקיל

### gsd-orchestration (v2.0.0)
- 11 פקודות לניהול מחזור חיי פרויקט מלא
- הנדסת קונטקסט למניעת "ריקבון קונטקסט"
- ביצוע משימות אטומיות עם אימות
- סקריפטי Python לבדיקת תקינות

### agent-architect (v1.0.0)
- תהליך ראיון ארכיטקטורה ב-5 שלבים
- תבניות קוד לכל דפוסי הסוכנים
- Guardrails ומוניטורינג
- אינטגרציה עם Ralph Command Center

### ml-dl-skills (v1.0.0)
- 17 תת-סקילים מתמחים:
  - יסודות, PyTorch, NLP, Vision
  - Transformers, RAG, Fine-tuning
  - Generative AI, Reinforcement Learning
  - MLOps, פרשנות מודלים
- תמיכה בעברית ואנגלית

### prompt-master (v1.0.0)
- תהליך הנדסת פרומפטים ב-5 שלבים
- 12+ טכניקות עם מטריצת בחירה
- 4 מסגרות (CO-STAR, RISEN, XML-First, Mega-Prompt)
- רובריקה להערכת איכות ב-10 נקודות

### svg-logo-designer (v1.0.0)
- תהליך עיצוב ב-7 שלבים
- מדריך פסיכולוגיית צבעים
- תבניות מרובות (מלאה, מהירה, עברית)
- 30-75 קבצי SVG לפרויקט

## תיעוד

- [מדריך התקנה](docs/INSTALLATION.md)
- [מפת אינטגרציה](docs/INTEGRATION-MAP.md)
- [התחלה מהירה](docs/QUICKSTART.md)
- [מדריך Windows](docs/WINDOWS-GUIDE.md)

### מדריכי הפקת מקסימום

- [GSD Mastery](docs/MAX-VALUE-GUIDES/gsd-mastery.md)
- [Agent Architect Mastery](docs/MAX-VALUE-GUIDES/agent-architect-mastery.md)
- [ML/DL Skills Mastery](docs/MAX-VALUE-GUIDES/ml-dl-mastery.md)
- [Prompt Master Mastery](docs/MAX-VALUE-GUIDES/prompt-master-mastery.md)
- [SVG Logo Designer Mastery](docs/MAX-VALUE-GUIDES/svg-logo-mastery.md)

## דוגמאות

ראה את תיקיית [examples/](examples/) לפרויקטים מלאים:

- `gsd-todo-api/` - דוגמה למבנה פרויקט GSD
- `research-agent-system/` - מערכת סוכנים שנבנתה עם agent-architect

## דרישות

- [Claude Code CLI](https://claude.ai/download) מותקן ומאומת
- Windows 10/11, macOS 10.15+, או Linux
- Python 3.8+ (לסקריפטי בדיקה)

## תרומה

ראה [CONTRIBUTING.md](CONTRIBUTING.md) להנחיות.

## רישיון

MIT - ראה [LICENSE](LICENSE)

---

נוצר עם Claude Code
