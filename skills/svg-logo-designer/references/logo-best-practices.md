# SVG Logo Designer - Best Practices & Optimal Prompts

## Quick Reference - Copy & Paste Ready Commands

---

## 1. STARTUP COMMAND - The Perfect Brief (Hebrew/English)

### Template A: Full Professional Brief (Maximum Output)
```
/svg-logo-designer

Create a complete logo package for "[BRAND NAME]".

## Brand Info
- Company: [Name]
- Industry: [e.g., Tech/SaaS, Food, Finance, Fashion, Health]
- Target Audience: [e.g., Young professionals 25-35, Enterprise B2B]
- Brand Personality: [Pick 3-4: modern, classic, playful, serious, bold, elegant, friendly, tech, minimal, luxury, organic]
- Competitors: [2-3 competitor names for differentiation]

## Design Requirements
- Logo Type: Combination Mark (icon + text)
- Style: Modern minimalist with geometric elements
- Colors: [Primary color + secondary, OR "suggest based on industry"]
- Visual Metaphors: [e.g., speed, connection, growth, trust, innovation]

## Deliverables Required
- 4 different concepts
- Each concept in 5 layouts: horizontal, vertical, square, icon-only, text-only
- Color variations: full color, monochrome dark, monochrome light, reversed
- Save all SVG files to ./logos/ directory
- Include usage guidelines document

## Technical
- Must work at all sizes (favicon to billboard)
- Accessible SVG with title/desc tags
- Optimized paths, clean semantic code
- viewBox-based scalability
```

### Template B: Quick & Effective (Minimum Effort, Great Results)
```
/svg-logo-designer

Logo for "[BRAND NAME]" - [industry].
Personality: [3 adjectives].
Colors: [preference or "your choice"].
Type: combination mark.
Give me 3 concepts, all layouts, all color variations.
Save to ./logos/
```

### Template C: Hebrew Brief (תבנית בעברית)
```
/svg-logo-designer

צור חבילת לוגו מקצועית עבור "[שם המותג]".

## פרטי המותג
- שם: [שם]
- תחום: [טכנולוגיה/מזון/פיננסים/אופנה/בריאות]
- קהל יעד: [מאפיינים]
- אישיות המותג: [מודרני/קלאסי/שובב/רציני/אלגנטי/ידידותי]

## דרישות עיצוב
- סוג לוגו: Combination Mark (אייקון + טקסט)
- סגנון: מינימליסטי מודרני
- צבעים: [העדפה]
- 4 קונספטים שונים
- כל הלייאאוטים: אופקי, אנכי, ריבועי, אייקון בלבד, טקסט בלבד
- וריאציות צבע: full color, monochrome, reversed

שמור את כל הקבצים ב-./logos/
כלול מסמך הנחיות שימוש
```

---

## 2. ITERATION COMMANDS - Refining Results

### After First Round - Select & Refine
```
I like Concept [X] the most. Please:
1. Keep the [icon/color/shape] but make it [bolder/softer/more geometric/more organic]
2. Try 3 new color palettes for this concept
3. Adjust the typography to be [more modern/classic/bold/thin]
4. Create all 5 layouts with the refined version
5. Save everything to ./logos/final/
```

### Requesting Specific Changes
```
For Concept [X]:
- Make the icon [larger/smaller/more abstract/more detailed]
- Change primary color to [#hex]
- Try a [serif/sans-serif/geometric/humanist] font for the wordmark
- Add [gradient/shadow/3D effect/texture] to the icon
- Reduce the whitespace between icon and text
```

### A/B Comparison Request
```
Create two versions of Concept [X]:
Version A: Keep current design but with [change]
Version B: Same concept but with [different change]
Show them side by side with horizontal layouts
```

---

## 3. SPECIFIC LOGO TYPE COMMANDS

### For Tech/SaaS Startups
```
/svg-logo-designer

Tech startup logo for "[NAME]" - [what the product does].
Style: Clean, modern, trustworthy. Think Stripe/Linear/Vercel aesthetic.
Colors: Blue-purple gradient primary, dark gray text
Type: Combination mark with abstract geometric icon
Must feel: premium, innovative, reliable
4 concepts, all layouts, save to ./logos/
```

### For Food/Restaurant
```
/svg-logo-designer

Restaurant logo for "[NAME]" - [cuisine type].
Style: [Elegant/Rustic/Modern/Traditional]. Warm and inviting.
Colors: [Warm earth tones / Bold reds / Natural greens]
Type: Emblem or combination mark
Must feel: appetizing, authentic, memorable
Include a visual element related to [food/cooking/ingredients]
3 concepts, all layouts, save to ./logos/
```

### For Personal Brand / Creator
```
/svg-logo-designer

Personal brand logo for "[NAME]".
I am a [profession/role] in [industry].
Style: [Professional/Creative/Bold/Minimal]
Colors: [preference]
Type: Lettermark or abstract mark
Must be distinctive on social media profiles and business cards
3 concepts, all layouts, save to ./logos/
```

### For E-commerce / Product Brand
```
/svg-logo-designer

Product brand logo for "[NAME]" - [product category].
Target: [demographic]
Style: [Premium/Affordable/Eco/Fun]
Must work on: packaging, website, social media, merchandise
Colors: [preference]
Type: Combination mark
Need packaging-ready versions (with clear backgrounds)
4 concepts, all layouts, save to ./logos/
```

---

## 4. ADVANCED TECHNIQUES

### Maximum Quality Prompt Additions
Add these lines to any prompt for better results:

```
## Quality Boosters (add to any prompt):

- Use golden ratio proportions where possible
- Ensure the icon works as a 16x16 favicon (simplify at small sizes)
- Apply optical alignment (not just mathematical alignment)
- Consider negative space for hidden meaning/cleverness
- Make sure text is legible at 100px width minimum
- Use professional font pairings (not default system fonts)
- Every path should be optimized - no unnecessary anchor points
- Include aria-labelledby for accessibility
- Define colors in <defs><style> for easy theme switching
```

### Request Animated Logo (Bonus)
```
For the final selected logo, also create:
1. A CSS-animated SVG version with subtle entrance animation
2. A loading/spinner version using just the icon
Save animated versions to ./logos/animated/
```

### Request Brand Identity Extension
```
Based on the selected logo, also create:
1. Color palette documentation (primary, secondary, accent, neutrals)
2. Social media profile picture versions (circle-cropped)
3. Email signature version (small horizontal)
4. Favicon .ico instructions
5. Business card layout suggestion
Save to ./brand-identity/
```

---

## 5. EVALUATION CHECKLIST

After receiving logo concepts, evaluate with these criteria:

| Criterion | Question to Ask |
|-----------|----------------|
| Simplicity | Can I draw it from memory? |
| Scalability | Does it look good at 16px AND 1600px? |
| Uniqueness | Is it distinct from competitors? |
| Relevance | Does it fit the industry/brand? |
| Timelessness | Will it still look good in 10 years? |
| Versatility | Works on white, black, and colored backgrounds? |
| Memorability | Would someone recognize it after seeing it once? |

---

## 6. FILE ORGANIZATION BEST PRACTICE

Request this structure for the final delivery:
```
logos/
  concept-1-[name]/
    horizontal/
      full-color.svg
      monochrome-dark.svg
      monochrome-light.svg
      reversed.svg
    vertical/
      [same set]
    square/
      [same set]
    icon-only/
      [same set]
    text-only/
      [same set]
  concept-2-[name]/
    [same structure]
  final-selected/
    [all variations of chosen concept]
  brand-guidelines.md
  color-palette.md
```

---

## 7. PRO TIPS

1. **Always request 3-5 concepts** - More concepts = better chance of finding the right direction
2. **Be specific about personality** - "Modern and trustworthy" gives better results than "nice looking"
3. **Name your competitors** - This helps differentiate your design
4. **Request icon-only versions** - Essential for favicons, app icons, social media
5. **Ask for monochrome versions** - You'll need them for faxes, stamps, B&W print
6. **Specify where the logo will be used** - Website, print, merchandise all have different needs
7. **Iterate at least twice** - First round explores, second round refines
8. **Request the reversed version** - For dark mode and dark backgrounds
9. **Ask for usage guidelines** - Professional delivery includes do's and don'ts
10. **Test at multiple sizes** - Always ask to see the logo at small (32px) and large (500px+) sizes

---

## Quick Command Cheat Sheet

| Goal | Command |
|------|---------|
| Start fresh logo | `/svg-logo-designer` + full brief |
| Quick logo | `/svg-logo-designer` + quick brief (Template B) |
| Refine concept | "Refine Concept X: [specific changes]" |
| More variations | "Create 3 more color variations for Concept X" |
| Different style | "Redesign Concept X in [vintage/modern/minimal] style" |
| Export guide | "Provide SVG to PNG export instructions" |
| Brand package | "Create full brand identity from selected logo" |
| Animated version | "Create CSS-animated SVG version" |
