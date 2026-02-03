# GSD Quick Brief - התחלה מהירה

**מדריך קצר**: איך להתחיל לעבוד עם פרויקט חדש ב-VS Code Extension עם GSD + agent-architect

---

## 🚀 התחלה מהירה (5 דקות)

### 1. פתח VS Code בתיקיית הפרויקט

```bash
# אופציה A: תיקייה חדשה
mkdir my-new-project
cd my-new-project
code .

# אופציה B: פרויקט קיים
code path/to/existing/project
```

### 2. פתח את Claude Code Panel

ב-VS Code:
- **לחץ על אייקון Claude** בסרגל הצד (Activity Bar)
- או **Ctrl+Shift+P** (Windows) / **Cmd+Shift+P** (Mac) → "Claude Code: Open"
- או קיצור מקלדת שהגדרת

תראה panel של Claude בצד.

### 3. אתחל את הפרויקט עם GSD

בצ'אט של Claude Code:

```
/gsd init
```

תענה על 5 שאלות:
1. **תיאור הפרויקט** - מה אתה בונה?
2. **בעיה מרכזית** - מה הבעיה שהפרויקט פותר?
3. **קהל יעד** - למי זה?
4. **טק-סטאק** - טכנולוגיות (Python, React, FastAPI, וכו')
5. **קריטריוני הצלחה** - איך תדע שהצלחת?

**תוצאה**: GSD יוצר מבנה פרויקט עם roadmap של שלבים.

### 4. התחל עם השלב הראשון

בצ'אט:

```
/gsd discuss 1
```

**GSD ישאל**: "להריץ ראיון ארכיטקטוני עם agent-architect?"

**תלחץ על כפתור** (או תכתוב מספר):
- **[1] כן (מומלץ!)** → ראיון מקצועי 5 שלבים שיעזור לך לתכנן נכון
- **[2] לא** → שיחה רגילה על דרישות

**למה כן?** agent-architect עוזר לך לקבל החלטות ארכיטקטוניות נכונות מההתחלה:
- בחירת תבניות (patterns)
- בחירת כלים וספריות
- אבטחה + production readiness
- תכנון יישום

### 5. תכנון → ביצוע → בדיקה

בצ'אט:

```
/gsd plan 1
```
Claude יצור משימות אטומיות (2-3) מבוססות על הארכיטקטורה.

```
/gsd execute 1
```
Claude יבצע כל משימה עם קונטקסט רענן - איכות מושלמת!

```
/gsd verify 1
```
בדיקות אוטומטיות + ידניות.

```
/gsd complete 1
```
סיום שלב, עבור לשלב הבא.

### 6. המשך לשלבים הבאים

```
/gsd discuss 2
/gsd plan 2
/gsd execute 2
/gsd verify 2
/gsd complete 2
# ...
```

---

## 💡 תהליך עבודה מומלץ

### אופציה A: מקסימום איכות (מומלץ לפרויקטים חשובים)

**בצ'אט של Claude Code:**

```
/gsd init
```
→ יצירת roadmap

**לכל שלב:**
```
/gsd discuss N
```
→ בחר [1] להריץ agent-architect ✅
→ ראיון 5 שלבים מקצועי

```
/gsd plan N
```
→ תכנון מבוסס ארכיטקטורה

```
/gsd execute N
```
→ ביצוע עם קונטקסט רענן

```
/gsd verify N
```
→ בדיקות אוטומטיות + ידניות

```
/gsd complete N
```
→ סיום שלב

**יתרונות**:
- ארכיטקטורה מקצועית לכל שלב
- החלטות מתועדות
- איכות עקבית
- פחות באגים

### אופציה B: מהיר + חכם (לפרויקטים קטנים/בינוניים)

**בצ'אט:**

```
/gsd init
```

**שלבים פשוטים: דלג על architect**
```
/gsd discuss 1
```
→ בחר [2] ללא architect

**שלבים מורכבים: השתמש ב-architect**
```
/gsd discuss 2
```
→ בחר [1] עם architect ✅

**המשך רגיל:**
```
/gsd plan N
/gsd execute N
/gsd verify N
/gsd complete N
```

**יתרונות**:
- מהיר יותר לשלבים פשוטים
- מקצועי רק שם שצריך

---

## 🎯 כללי אצבע

### מתי להשתמש ב-agent-architect? (בחירה [1])

✅ **כן - תריץ agent-architect כש:**
- שלב מורכב (API, מערכת AI, microservices, ארכיטקטורה)
- לא בטוח איזה כלים/ספריות לבחור
- צריך אבטחה + production readiness
- רוצה החלטות מתועדות
- פרויקט חשוב/ייצור

❌ **לא - דלג על architect כש:**
- שלב פשוט מאוד (config file, simple CRUD)
- כבר יודע בדיוק מה לעשות
- פרוטוטייפ זמני
- תיקון קטן

**ברירת מחדל מומלצת**: תמיד [1] אם לא בטוח!

---

## 📁 מבנה הקבצים שנוצר

```
.gsd/
├── PROJECT.md              # חזון, טק-סטאק, מטרות
├── REQUIREMENTS.md         # דרישות מפורטות
├── ROADMAP.md              # רשימת שלבים עם סטטוס
├── STATE.md                # מצב נוכחי, פעולה הבאה
└── phases/
    ├── phase-1/
    │   ├── CONTEXT.md      # החלטות מהdiscuss
    │   ├── PLAN-1.md       # משימה 1
    │   ├── PLAN-2.md       # משימה 2
    │   └── SUMMARY.md      # סיכום מה נבנה
    │
    └── phase-2/
        ├── CONTEXT.md
        ├── ARCHITECTURE.md  ← מagent-architect!
        ├── PLAN-1.md
        ├── PLAN-2.md
        └── SUMMARY.md
```

---

## ⚡ פקודות שימושיות

**בצ'אט של Claude Code:**

```
/gsd status
```
בדיקת מצב בכל עת - איפה אתה, מה הבא

```
/gsd add-phase
```
הוספת שלב חדש באמצע הפרויקט

```
/gsd pause
```
השהיה לפני סגירת VS Code (שומר מצב)

```
/gsd resume
```
המשך עבודה אחרי פתיחה מחדש

```
/gsd quick "add logging to auth module"
```
משימה מהירה ללא תכנון מלא

---

## 🔥 טיפים חשובים

### 1. תמיד `/gsd status` קודם
```
פתחת את VS Code? פתח Claude Code panel ותכתוב:

/gsd status

תראה:
- באיזה שלב אתה
- מה בוצע
- מה הפעולה הבאה
```

### 2. אל תדלג על `discuss`
```
❌ רע - ישר לתכנון
/gsd plan 1

✅ טוב - קודם discuss
/gsd discuss 1
/gsd plan 1
```

### 3. תן ל-agent-architect לעזור
```bash
# כשמוצעת אופציה [1] (agent-architect)
# אל תפחד - זה חוסך זמן!

# הראיון:
# Phase 1: 3-5 דקות (בחירת גישה)
# Phase 2: 5-7 דקות (הגדרת מרכיבים)
# Phase 3: 3-5 דקות (ארכיטקטורה)
# Phase 4: 5-7 דקות (אבטחה, monitoring)
# Phase 5: 2 דקות (אישור)
#
# סה"כ: ~20-30 דקות
# תוצאה: ארכיטקטורה מקצועית שחוסכת שעות של טעויות!
```

### 4. קונטקסט רענן = קסם GSD
```bash
# GSD מבטיח שכל משימה מתחילה עם קונטקסט רענן
# לא צריך לעשות כלום - זה אוטומטי!

# משימה 1: 1.5K tokens (איכות מושלמת)
# משימה 2: 1.3K tokens (איכות מושלמת)
# משימה 50: 1.6K tokens (עדיין מושלמת!)
```

### 5. Git commits אוטומטיים
```
GSD עושה commit אחרי כל משימה:
feat(phase-2): implement triage agent

יתרון: git bisect מוצא באגים בדיוק
```

---

## 💻 טיפים ייחודיים ל-VS Code Extension

### 1. שמור את Claude Code Panel פתוח
- **המלצה**: דביקת Panel לצד ימין או שמאל
- **למה**: גישה מהירה, רואה את כל התהליך
- **איך**: גרור את Claude panel למיקום נוח

### 2. עבוד עם Split View
```
📁 Explorer (שמאל)     |  💬 Claude Code (ימין)
├── .gsd/              |  /gsd status
│   ├── PROJECT.md     |
│   ├── ROADMAP.md     |  [שיחה עם Claude]
│   └── phases/        |
├── src/               |
└── tests/             |
```
**יתרון**: רואה את המבנה + מדבר עם Claude בו-זמנית

### 3. השתמש ב-@mentions
כש-Claude Code תומך ב-@mentions, אתה יכול:
```
@file src/main.py explain this
@folder .gsd/ show me the current phase
```

### 4. קיצורי מקלדת
הגדר קיצור ל-Claude Code panel:
- `Ctrl+K Ctrl+C` (או custom)
- גישה מהירה מכל מקום

### 5. עבוד עם Git בצד
```
Terminal (למטה)      |  Claude Code (צד)
$ git status          |  /gsd execute 1
                      |
[רואה commits]        |  [Claude עושה את העבודה]
```

### 6. כשיש שגיאה
אם `execute` נתקע:
1. תעתיק את השגיאה
2. תשאל ב-chat: "fix this error: [paste]"
3. Claude יתקן בהקשר של GSD

---

## 🎓 דוגמה מלאה: יום ראשון בפרויקט

### 09:00 - פתיחת VS Code
```bash
cd ~/projects/my-ai-assistant
code .
```
**פתח Claude Code panel** (אייקון בסרגל הצד)

### 09:05 - אתחול
**בצ'אט:**
```
/gsd init
```

Claude שואל 5 שאלות, אתה עונה:
- "AI assistant for research with web dashboard"
- "Researchers spend hours searching papers manually"
- "Academic researchers"
- "Python, FastAPI, Claude Agent SDK, React"
- "Can find relevant papers in < 5 minutes"

**GSD יוצר roadmap:**
- Phase 1: Database & Knowledge Base
- Phase 2: AI Research Agents ✨
- Phase 3: Web Dashboard
- Phase 4: Integration & Testing

### 09:15 - שלב 1 (פשוט - ללא architect)
```
/gsd discuss 1
```
→ בחר [2] לא - פשוט DB, לא צריך architect

```
/gsd plan 1
```
→ יוצר 3 משימות

```
/gsd execute 1
```
→ מבצע - 45 דקות

```
/gsd verify 1
```
→ בדיקות - 10 דקות

```
/gsd complete 1
```
→ ✅ Phase 1 done!

### 10:30 - שלב 2 (AI - עם architect!)
```
/gsd discuss 2
```
→ בחר [1] כן! להריץ agent-architect ✅

**agent-architect מנהל ראיון:**
- Phase 1: ReAct pattern
- Phase 2: 3 agents (Search, Extract, Summarize)
- Phase 3: Sequential orchestration
- Phase 4: Rate limiting, citations, guardrails
- Phase 5: ✅ approved

### 11:00 - תכנון + ביצוע
```
/gsd plan 2
```
→ תכנון מבוסס ארכיטקטורה

```
/gsd execute 2
```
→ 2 שעות של ביצוע מושלם!

### 13:00 - הפסקת צהריים
```
/gsd pause
```
→ שומר מצב

**סוגר את VS Code, הולך לאכול 🍔**

### 14:00 - חזרה לעבודה
**פותח VS Code שוב**
```bash
code ~/projects/my-ai-assistant
```

**פותח Claude Code panel**
```
/gsd resume
```
→ Claude מזכיר לך איפה היית

```
/gsd verify 2
/gsd complete 2
```
→ ✅ Phase 2 done!

### 15:00 - שלב 3 (Dashboard)
```
/gsd discuss 3
```
→ בחר [1] כן - React dashboard עם architect

**...והמשך כך עד סיום הפרויקט** 🚀

---

## 📊 סטטיסטיקות (למה GSD + architect עובד)

**ללא GSD**:
- משימה 1: איכות ★★★★★
- משימה 5: איכות ★★★☆☆
- משימה 10: איכות ★★☆☆☆ (באגים, חסר tests)

**עם GSD + architect**:
- משימה 1: איכות ★★★★★
- משימה 5: איכות ★★★★★
- משימה 50: איכות ★★★★★ (עדיין מושלם!)

**סיבה**: קונטקסט רענן + ארכיטקטורה מתוכננת = איכות עקבית.

---

## 🎯 TL;DR - הכי קצר

### 1. פתח VS Code בתיקיית פרויקט
```bash
code my-project
```

### 2. פתח Claude Code Panel
לחץ על אייקון Claude בצד, או Ctrl+Shift+P → "Claude Code: Open"

### 3. אתחל בצ'אט
```
/gsd init
```

### 4. לכל שלב בצ'אט:
```
/gsd discuss N    → [1] כן לarchitect (מומלץ!) או [2] לא
/gsd plan N       → תכנון
/gsd execute N    → ביצוע
/gsd verify N     → בדיקות
/gsd complete N   → סיום
```

### 5. בדוק מצב בכל עת
```
/gsd status
```

**זהו! פשוט כמו שזה נשמע.** 🚀

---

## 🆘 עזרה נוספת

- מדריך מקיף: [SKILL.md](SKILL.md)
- תהליכי עבודה: [references/WORKFLOW.md](references/WORKFLOW.md)
- אינטגרציה עם architect: [references/ARCHITECT-INTEGRATION.md](references/ARCHITECT-INTEGRATION.md)
- עקרונות context: [references/CONTEXT-ENGINEERING.md](references/CONTEXT-ENGINEERING.md)

---

**תזכורת**: המורכבות במערכת, לא בתהליך שלך. GSD + agent-architect דואגים לכל השאר.

**בהצלחה! 🚀**
