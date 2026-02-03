# Convolutional Feature Extraction (CNN Basics)

<!-- Hebrew: חילוץ פיצ'רים באמצעות Convolutional Neural Networks עם דגש על הבנת פילטרים ועיבוד תמונה -->

---

## Table of Contents

1. [When to Use](#when-to-use)
2. [Decision Logic](#decision-logic)
3. [Implementation Steps](#implementation-steps)
4. [Code Template](#code-template)
   - [Basic Convolution](#basic-convolution)
   - [Visualization Helper Functions](#visualization-helper-functions)
   - [Creating Synthetic Test Images](#creating-synthetic-test-images)
5. [Filter Library (Kernel Reference)](#filter-library-kernel-reference)
   - [Blur Filters](#blur-filters-טשטוש)
   - [Edge Detection](#edge-detection-זיהוי-קצוות)
   - [Directional Edge Detection](#directional-edge-detection-זיהוי-קווים-מכוונים)
   - [Sharpen](#sharpen-חידוד)
   - [Ready-to-Use Filter Dictionary](#ready-to-use-filter-dictionary)
6. [Key Parameters](#key-parameters)
7. [Output Size Formula](#output-size-formula)
8. [Troubleshooting](#troubleshooting)
9. [Optimization Tricks](#optimization-tricks)
10. [Critical Pitfalls](#critical-pitfalls)
11. [vs Alternatives](#vs-alternatives)
12. [Real Example from Course](#real-example-from-course)
13. [Topics Covered Summary](#topics-covered-summary)
14. [Quick Checklist](#quick-checklist)
15. [Manual Convolution Calculation](#manual-convolution-calculation-understanding-the-math)
16. [Tensor Shapes Reference](#tensor-shapes-reference-critical)
17. [Blur + Sharpen Combination](#blur--sharpen-combination-course-pattern)
18. [Complete FilterLib from Course](#complete-filterlib-from-course)
19. [Creating Synthetic Test Images (Course Pattern)](#creating-synthetic-test-images-course-pattern)
20. [Chaining Filters (torch.rot90)](#chaining-filters-torchrot90)

---

## When to Use
Use when:
- הקלט הוא בעל מבנה מרחבי (Spatial Structure), כגון תמונות, שבו המיקום של הפיקסלים משמעותי.
<!-- Hebrew: The input has spatial structure (like images) where pixel position is meaningful -->
- המטרה היא זיהוי דפוסים מקומיים (Patterns) כמו קווים, קצוות (Edges) או צורות, ללא תלות במיקומם בתמונה.
<!-- Hebrew: The goal is to identify local patterns like lines, edges, or shapes regardless of their position in the image -->

Don't use when:
- הקלט עבר "השטחה" (Flattening) לוקטור חד-ממדי לפני העיבוד, שכן פעולה זו מאבדת את התבניות המרחביות.
<!-- Hebrew: The input was flattened to a 1D vector before processing, as this loses spatial patterns -->
- אין חשיבות לקרבה גיאוגרפית בין הנתונים בקלט.
<!-- Hebrew: There is no importance to geographic proximity between data in the input -->

## Decision Logic
Problem: בחירת פילטר (Kernel) לזיהוי פיצ'רים ספציפיים
<!-- Hebrew: Choosing a filter (Kernel) to identify specific features -->
├─ If [רעש בתמונה מפריע לזיהוי] → השתמש ב-Gaussian Blur או Sobel (פחות רגיש לרעש).
<!-- Hebrew: If [noise in image interferes with detection] → Use Gaussian Blur or Sobel (less sensitive to noise) -->
├─ If [צריך לחדד את התמונה] → השתמש ב-Sharpen Filter (ערך חיובי גבוה במרכז, שליליים מסביב).
<!-- Hebrew: If [need to sharpen the image] → Use Sharpen Filter (high positive value in center, negatives around) -->
├─ If [זיהוי גבולות אנכיים] → השתמש בפילטר עם מעבר מחיוב לשלילי בציר ה-X (למשל `[[-1, 2, -1], ...]`).
<!-- Hebrew: If [vertical edge detection] → Use filter with transition from positive to negative on X-axis -->
└─ If [זיהוי גבולות אופקיים] → השתמש בפילטר עם מעבר מחיוב לשלילי בציר ה-Y (למשל `[[-1, -1, -1], ...]`).
<!-- Hebrew: If [horizontal edge detection] → Use filter with transition from positive to negative on Y-axis -->

## Implementation Steps
1. **עיצוב המימדים (Reshaping):** טעות נפוצה היא העברת מטריצה דו-ממדית (HxW). הפונקציה `conv2d` חייבת לקבל טנזור 4-ממדי: `(Batch Size, Channels, Height, Width)`.
<!-- Hebrew: Dimension shaping: Common mistake is passing 2D matrix (HxW). conv2d must receive 4D tensor: (Batch Size, Channels, Height, Width) -->
2. **טעינת תמונה והמרה:** טען תמונה, המר לגווני אפור (אם צריך), נרמל לטווח 0-1, והפוך ל-Float Tensor.
<!-- Hebrew: Load image and convert: Load image, convert to grayscale (if needed), normalize to 0-1 range, convert to Float Tensor -->
3. **הגדרת הפילטר:** הגדר את משקולות הפילטר ידנית (לצורך הבנה/עיבוד תמונה קלאסי) או כפרמטרים לאימון. הקפד על `padding` מתאים כדי לשמור על גודל התמונה.
<!-- Hebrew: Define the filter: Set filter weights manually (for understanding/classic image processing) or as trainable parameters. Ensure appropriate padding to preserve image size -->

## Code Template

### Basic Convolution
```python
import torch
import torch.nn.functional as F
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt

# 1. טעינת תמונה והמרה ל-Tensor במימדים הנכונים
# Load image -> convert to grayscale -> normalize -> resize to (1, 1, H, W)
rgb_img = Image.open('image.jpg')
img_bw = rgb_img.convert(mode="L")
img_array = np.array(img_bw) / 255.0  # Normalize
image_tensor = torch.FloatTensor(img_array).unsqueeze(0).unsqueeze(0) # Batch x Channels x H x W

# 2. הגדרת פילטר (דוגמה: Edge Detection)
# Filter dimensions: NumberOfFilters x Channels x H x W
filter_weights = torch.tensor([[0, -1, 0],
                               [-1, 4, -1],
                               [0, -1, 0]], dtype=torch.float32)
filter_tensor = filter_weights.reshape(1, 1, 3, 3)

# 3. ביצוע הקונבולוציה
# padding=1 שומר על גודל התמונה עבור פילטר 3x3
output = F.conv2d(image_tensor, filter_tensor, padding=1)

# Visualization
plt.imshow(output.squeeze(), cmap='gray')
plt.axis('off')
plt.show()
```

### Visualization Helper Functions
```python
def apply_filters(image_tensor, filters_dict, padding=1):
    """
    Apply multiple filters to an image and display results.

    Args:
        image_tensor: Shape (1, 1, H, W) grayscale image
        filters_dict: Dict of {name: filter_tensor} where filter_tensor is (3,3) or (1,1,3,3)
        padding: Padding to apply (default 1 for same-size output with 3x3 filters)
    """
    n_filters = len(filters_dict)
    fig, axes = plt.subplots(1, n_filters + 1, figsize=(4 * (n_filters + 1), 4))

    # Original image
    axes[0].imshow(image_tensor.squeeze(), cmap='gray')
    axes[0].set_title('Original')
    axes[0].axis('off')

    for idx, (name, kernel) in enumerate(filters_dict.items(), 1):
        # Ensure correct dimensions
        if kernel.dim() == 2:
            kernel = kernel.reshape(1, 1, *kernel.shape)

        output = F.conv2d(image_tensor, kernel, padding=padding)

        axes[idx].imshow(output.squeeze(), cmap='gray')
        axes[idx].set_title(name)
        axes[idx].axis('off')

    plt.tight_layout()
    plt.show()


def test_image_with_plot(image_tensor, filter_tensor, filter_name="Filter"):
    """
    Display filter matrix alongside its effect on image.
    """
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))

    # Original
    axes[0].imshow(image_tensor.squeeze(), cmap='gray')
    axes[0].set_title('Original')
    axes[0].axis('off')

    # Filter matrix visualization
    kernel_2d = filter_tensor.squeeze()
    im = axes[1].imshow(kernel_2d, cmap='RdBu', vmin=-3, vmax=3)
    axes[1].set_title(f'{filter_name} Kernel')
    for i in range(kernel_2d.shape[0]):
        for j in range(kernel_2d.shape[1]):
            axes[1].text(j, i, f'{kernel_2d[i,j]:.1f}', ha='center', va='center')
    plt.colorbar(im, ax=axes[1])

    # Result
    if filter_tensor.dim() == 2:
        filter_tensor = filter_tensor.reshape(1, 1, *filter_tensor.shape)
    output = F.conv2d(image_tensor, filter_tensor, padding=1)
    axes[2].imshow(output.squeeze(), cmap='gray')
    axes[2].set_title('Result')
    axes[2].axis('off')

    plt.tight_layout()
    plt.show()
```

### Creating Synthetic Test Images
```python
import torch
import matplotlib.pyplot as plt

def create_test_images(size=64):
    """
    Create synthetic test images for filter experimentation.
    Returns dict of image tensors in (1, 1, H, W) format.
    """
    # Create coordinate grids
    y, x = torch.meshgrid(
        torch.linspace(-1, 1, size),
        torch.linspace(-1, 1, size),
        indexing='ij'
    )

    images = {}

    # Vertical lines
    images['vertical_lines'] = ((x * 10).sin() > 0).float()

    # Horizontal lines
    images['horizontal_lines'] = ((y * 10).sin() > 0).float()

    # Diagonal lines (main diagonal)
    images['diagonal_main'] = (((x + y) * 10).sin() > 0).float()

    # Diagonal lines (anti-diagonal)
    images['diagonal_anti'] = (((x - y) * 10).sin() > 0).float()

    # Circle
    images['circle'] = ((x**2 + y**2).sqrt() < 0.5).float()

    # Grid
    images['grid'] = (((x * 10).sin() > 0) | ((y * 10).sin() > 0)).float()

    # Gradient
    images['gradient'] = (x + 1) / 2

    # Convert all to (1, 1, H, W) format
    for name in images:
        images[name] = images[name].unsqueeze(0).unsqueeze(0)

    return images

# Usage:
# test_images = create_test_images()
# apply_filters(test_images['vertical_lines'], filters_dict)
```

## Filter Library (Kernel Reference)

ספריית פילטרים מוכנים לשימוש עם המטריצות המדויקות:
<!-- Hebrew: Ready-to-use filter library with exact matrices -->

### Blur Filters (טשטוש)
```python
# Average/Box Blur - החלקה פשוטה (ממוצע)
box_blur = torch.tensor([
    [1, 1, 1],
    [1, 1, 1],
    [1, 1, 1]
], dtype=torch.float32) / 9.0

# Gaussian Blur - החלקה משוקללת (פחות רגיש לקצוות)
gaussian_blur = torch.tensor([
    [1, 2, 1],
    [2, 4, 2],
    [1, 2, 1]
], dtype=torch.float32) / 16.0
```

### Edge Detection (זיהוי קצוות)
```python
# Laplacian - זיהוי שינויים חדים בכל הכיוונים
laplacian = torch.tensor([
    [0, -1, 0],
    [-1, 4, -1],
    [0, -1, 0]
], dtype=torch.float32)

# Alternative Laplacian (8-connected)
laplacian_8 = torch.tensor([
    [-1, -1, -1],
    [-1,  8, -1],
    [-1, -1, -1]
], dtype=torch.float32)
```

### Directional Edge Detection (זיהוי קווים מכוונים)
```python
# Sobel Vertical - גבולות אנכיים (פחות רגיש לרעש)
sobel_vertical = torch.tensor([
    [-1, 0, 1],
    [-2, 0, 2],
    [-1, 0, 1]
], dtype=torch.float32)

# Sobel Horizontal - גבולות אופקיים
sobel_horizontal = torch.tensor([
    [-1, -2, -1],
    [ 0,  0,  0],
    [ 1,  2,  1]
], dtype=torch.float32)

# Simple Vertical Edge
vertical_edge = torch.tensor([
    [-1, 2, -1],
    [-1, 2, -1],
    [-1, 2, -1]
], dtype=torch.float32)

# Simple Horizontal Edge
horizontal_edge = torch.tensor([
    [-1, -1, -1],
    [ 2,  2,  2],
    [-1, -1, -1]
], dtype=torch.float32)

# Main Diagonal (↘)
diagonal_main = torch.tensor([
    [-1, -1,  2],
    [-1,  2, -1],
    [ 2, -1, -1]
], dtype=torch.float32)

# Anti-Diagonal (↙)
diagonal_anti = torch.tensor([
    [ 2, -1, -1],
    [-1,  2, -1],
    [-1, -1,  2]
], dtype=torch.float32)
```

### Sharpen (חידוד)
```python
# Standard Sharpen - הדגשת פרטים
sharpen = torch.tensor([
    [ 0, -1,  0],
    [-1,  5, -1],
    [ 0, -1,  0]
], dtype=torch.float32)

# Strong Sharpen
sharpen_strong = torch.tensor([
    [-1, -1, -1],
    [-1,  9, -1],
    [-1, -1, -1]
], dtype=torch.float32)
```

### Ready-to-Use Filter Dictionary
```python
def get_standard_filters():
    """Returns dictionary of common filters ready for conv2d"""
    filters = {
        'box_blur': torch.tensor([[1,1,1],[1,1,1],[1,1,1]], dtype=torch.float32) / 9,
        'gaussian': torch.tensor([[1,2,1],[2,4,2],[1,2,1]], dtype=torch.float32) / 16,
        'laplacian': torch.tensor([[0,-1,0],[-1,4,-1],[0,-1,0]], dtype=torch.float32),
        'sobel_v': torch.tensor([[-1,0,1],[-2,0,2],[-1,0,1]], dtype=torch.float32),
        'sobel_h': torch.tensor([[-1,-2,-1],[0,0,0],[1,2,1]], dtype=torch.float32),
        'sharpen': torch.tensor([[0,-1,0],[-1,5,-1],[0,-1,0]], dtype=torch.float32),
    }
    # Reshape all to (1, 1, 3, 3) for conv2d
    return {k: v.reshape(1, 1, 3, 3) for k, v in filters.items()}

# Usage:
# filters = get_standard_filters()
# output = F.conv2d(image, filters['sobel_v'], padding=1)
```

## Key Parameters
| Parameter | Values | When to Change |
|-----------|--------|----------------|
| `kernel_size` | לרוב 3x3 (כמו בדוגמאות) | כשרוצים לזהות פיצ'רים גדולים יותר או לבצע החלקה אגרסיבית יותר |
| `padding` | `0` (מכווץ תמונה), `1` (שומר גודל ב-3x3) | שנה ל-1 כאשר רוצים שהפלט יהיה במימדים זהים לקלט (Same Padding) |
| `stride` | `1` (ברירת מחדל), `>1` | הגדל כדי להקטין את מימדי הפלט (Downsampling) ולדלג על פיקסלים |
| `dtype` | `torch.float32` | חובה להשתמש ב-Float לחישובי רשתות נוירונים, לא Int |

## Output Size Formula

נוסחה לחישוב גודל הפלט:
<!-- Hebrew: Formula for calculating output size -->
```
Output_Size = floor((Input_Size + 2*Padding - Kernel_Size) / Stride) + 1
```

דוגמאות:
<!-- Hebrew: Examples -->
- Input 6x6, Kernel 3x3, Padding 0, Stride 1 → Output 4x4
- Input 6x6, Kernel 3x3, Padding 1, Stride 1 → Output 6x6 (same)
- Input 32x32, Kernel 3x3, Padding 1, Stride 2 → Output 16x16 (downsampled)

## Troubleshooting

**Problem:** שגיאת מימדים (RuntimeError/Dimension mismatch) בפונקציית `conv2d`.
<!-- Hebrew: Dimension error in conv2d function -->
→ **Cause:** התמונה נטענה כ-`(H, W)` או `(H, W, C)` והפונקציה מצפה ל-`(B, C, H, W)`.
<!-- Hebrew: Image loaded as (H, W) or (H, W, C) but function expects (B, C, H, W) -->
→ **Fix:** השתמש ב-`.unsqueeze(0).unsqueeze(0)` כדי להוסיף מימדי Batch ו-Channel.
<!-- Hebrew: Use .unsqueeze(0).unsqueeze(0) to add Batch and Channel dimensions -->

**Problem:** אזהרת "UserWarning: To copy construct from a tensor".
→ **Cause:** שימוש ב-`torch.tensor(existing_tensor)` שיוצר עותק מיותר בזיכרון.
<!-- Hebrew: Using torch.tensor(existing_tensor) creates unnecessary memory copy -->
→ **Fix:** השתמש ב-`.clone().detach()` או וודא שהקלט הוא numpy array לפני ההמרה.

**Problem:** תוצאה שחורה לחלוטין או לבנה לחלוטין
<!-- Hebrew: Result is completely black or white -->
→ **Cause:** הערכים בפלט קיצוניים (שליליים או גדולים מאוד) ו-matplotlib עושה clipping.
→ **Fix:** נרמל את הפלט: `output = (output - output.min()) / (output.max() - output.min())`

**Problem:** הפילטר לא מזהה את הדפוס הצפוי
<!-- Hebrew: Filter doesn't detect expected pattern -->
→ **Cause:** התמונה לא מנורמלת או הפילטר בכיוון הפוך.
→ **Fix:** וודא ערכי תמונה ב-[0,1], נסה `torch.rot90(filter, k=1)` לסיבוב הפילטר.

## Optimization Tricks

- **Sobel Filters:** לזיהוי גבולות בתמונות רועשות, העדף פילטר Sobel (משקולות מדורגות `[-1, 0, 1]` עם `[-2, 0, 2]` במרכז) על פני פילטר גבולות פשוט (`[-1, 1]`), כיוון שהוא ממצע את הרעש.
<!-- Hebrew: For edge detection in noisy images, prefer Sobel filter over simple edge filter as it averages out noise -->

- **Rotational Invariance (ידני):** אם הרשת לא לומדת, ניתן לסובב פילטרים ידנית (`torch.rot90`) כדי לזהות את אותו דפוס בכיוונים שונים (למשל קו אלכסוני).
<!-- Hebrew: If network doesn't learn, you can manually rotate filters to detect same pattern in different directions -->

- **Normalization:** נרמול ערכי הפיקסלים לטווח [0,1] (חילוק ב-255) קריטי להתכנסות וחישוב נכון של הפילטרים.
<!-- Hebrew: Normalizing pixel values to [0,1] range (dividing by 255) is critical for convergence and correct filter computation -->

- **Combining Filters:** לזיהוי קצוות כללי, ניתן לשלב Sobel אופקי ואנכי:
<!-- Hebrew: For general edge detection, combine horizontal and vertical Sobel -->
  ```python
  edges = torch.sqrt(sobel_h_output**2 + sobel_v_output**2)
  ```

- **Filter Visualization:** תמיד הצג את מטריצת הפילטר לצד התוצאה להבנה אינטואיטיבית:
<!-- Hebrew: Always display filter matrix alongside result for intuitive understanding -->
  ```python
  fig, axes = plt.subplots(1, 2)
  axes[0].imshow(filter.squeeze(), cmap='RdBu')  # Red-Blue colormap for +/-
  axes[1].imshow(output.squeeze(), cmap='gray')
  ```

## Critical Pitfalls

⚠️ **[טעות 1]: השטחה מוקדמת (Flattening)**
<!-- Hebrew: [Mistake 1]: Early Flattening -->
המרת התמונה לוקטור 1D מוקדם מדי מאבדת את המבנה המרחבי ולא מאפשרת לפילטרים לזהות דפוסים מקומיים. הימנע מ-flatten לפני שכבות הקונבולוציה.
<!-- Hebrew: Converting image to 1D vector too early loses spatial structure and prevents filters from identifying local patterns. Avoid flatten before convolution layers -->
```python
# ❌ Wrong - loses spatial structure
x = image.flatten()
x = linear_layer(x)

# ✅ Correct - preserve spatial structure for conv layers
x = conv_layer(image)  # image shape: (B, C, H, W)
x = x.flatten(start_dim=1)  # flatten only AFTER conv layers
x = linear_layer(x)
```

⚠️ **[טעות 2]: התעלמות מגודל הפלט**
<!-- Hebrew: [Mistake 2]: Ignoring output size -->
ביצוע קונבולוציה ללא padding מקטין את התמונה בכל שכבה (למשל תמונה 6x6 עם פילטר 3x3 הופכת ל-4x4), מה שעלול להוביל לאובדן מידע בקצוות.
<!-- Hebrew: Convolution without padding reduces image at each layer (e.g., 6x6 image with 3x3 filter becomes 4x4), which may lead to information loss at edges -->

⚠️ **[טעות 3]: שכחת Float dtype**
<!-- Hebrew: [Mistake 3]: Forgetting Float dtype -->
```python
# ❌ Wrong - integer tensor
filter = torch.tensor([[1, 0, -1], ...])  # dtype=int64!

# ✅ Correct - explicit float
filter = torch.tensor([[1, 0, -1], ...], dtype=torch.float32)
```

⚠️ **[טעות 4]: מימדי Filter לא נכונים**
<!-- Hebrew: [Mistake 4]: Incorrect Filter dimensions -->
`conv2d` מצפה לפילטר ב-`(out_channels, in_channels, H, W)`:
```python
# ❌ Wrong
filter_2d = torch.tensor([[0,-1,0],[-1,4,-1],[0,-1,0]])  # shape (3,3)
output = F.conv2d(image, filter_2d)  # ERROR!

# ✅ Correct
filter_4d = filter_2d.reshape(1, 1, 3, 3)  # (out_ch, in_ch, H, W)
output = F.conv2d(image, filter_4d, padding=1)
```

## vs Alternatives
| This | Alternative | Prefer This When | Prefer Alt When |
|------|-------------|------------------|-----------------|
| **Convolution (CNN)** | Fully Connected (FC) | הקלט הוא תמונה/וידאו, חשיבות למיקום מרחבי, חיסכון בפרמטרים (שיתוף משקולות) | הנתונים טבלאיים ללא קשר מרחבי בין העמודות |
| **Manual Filters** | Learned Filters | הבנה/debug, עיבוד תמונה קלאסי, דאטה מועט | יש מספיק דאטה לאימון, רוצים פילטרים אופטימליים למשימה |
| **Single Conv Layer** | Deep CNN | משימות פשוטות, הבנת הבסיס | משימות מורכבות (ImageNet classification) |

## Real Example from Course

**Task:** זיהוי קווי מתאר (Edges) בתמונה של כלב.
<!-- Hebrew: Identifying contour lines (Edges) in a dog image -->
→ **Approach:** המרת התמונה לשחור-לבן והפעלת פילטרים שונים: Laplacian, Sobel אנכי/אופקי.
<!-- Hebrew: Convert image to black-and-white and apply different filters: Laplacian, vertical/horizontal Sobel -->
→ **Result:** הפילטרים הדגישו את השינויים החדים בפיקסלים (הגבולות של הכלב), אך Sobel נתן תוצאה "נקייה" יותר מרעש מאשר זיהוי קווים פשוט.
<!-- Hebrew: Filters highlighted sharp pixel changes (dog boundaries), but Sobel gave "cleaner" result with less noise than simple line detection -->
→ **Lesson:** בחירת הפילטר (המשקולות) משפיעה דרמטית על הפיצ'רים שהרשת "רואה" בשכבות הראשונות.
<!-- Hebrew: Filter choice (weights) dramatically affects features the network "sees" in early layers -->

## Topics Covered Summary

### 1. יסודות הקוד והעבודה עם טנזורים (Tensors)
<!-- Hebrew: Code basics and working with Tensors -->
- **הכנת הסביבה:** ייבוא הספריות הנדרשות (`torch`, `matplotlib`, `PIL`) והגדרת המכשיר (CPU/GPU)
- **מניפולציה על תמונות:** יצירת תמונות סינתטיות (קווים, עיגולים, אלכסונים), טעינת תמונות אמיתיות, המרה לגווני אפור והפיכה לטנזורים
- **עיצוב המידע:** שינוי מימדי הטנזור (Reshape/Unsqueeze) להתאמה לקלט של `conv2d` - `(Batch, Channels, Height, Width)`

### 2. ספריית הפילטרים (Kernels)
<!-- Hebrew: Filter library (Kernels) -->
- **טשטוש (Blur):** פילטר ממוצע ופילטר גאוסי להחלקת התמונה
- **זיהוי קצוות (Edge Detection):** פילטר לפלסיאן להדגשת שינויים חדים
- **זיהוי קווים מכוונים:** קווים אנכיים, אופקיים ואלכסוניים (כולל גרסאות Sobel)
- **חידוד (Sharpen):** פילטר להדגשת פרטים

### 3. ביצוע הקונבולוציה בפועל
<!-- Hebrew: Performing convolution in practice -->
- **חישוב ידני מול אוטומטי:** החישוב המתמטי (dot product וסכימה) והשימוש ב-`torch.nn.functional.conv2d`
- **פרמטרים נוספים:** `padding` לשמירה על גודל, `stride` להשפעה על גודל Feature Map

### 4. ויזואליזציה
<!-- Hebrew: Visualization -->
- פונקציות עזר (`apply_filters`, `test_image_with_plot`) להצגת מטריצת הפילטר לצד התוצאה הוויזואלית

## Quick Checklist

□ וודא שהתמונה מנורמלת (0-1 float32)
<!-- Hebrew: Ensure image is normalized (0-1 float32) -->
□ וודא מימדי הטנזור הם `[Batch, Channel, Height, Width]`
<!-- Hebrew: Ensure tensor dimensions are [Batch, Channel, Height, Width] -->
□ בחר `kernel_size` (לרוב 3)
<!-- Hebrew: Choose kernel_size (usually 3) -->
□ הגדר `padding` אם רוצים לשמר גודל תמונה
<!-- Hebrew: Set padding if you want to preserve image size -->
□ בדוק ויזואלית את תוצאת הפילטר כדי לוודא שהפיצ'ר הרצוי מודגש
<!-- Hebrew: Visually check filter result to ensure desired feature is highlighted -->
□ וודא dtype=float32 לפילטר
<!-- Hebrew: Ensure dtype=float32 for filter -->
□ וודא מימדי הפילטר `(out_channels, in_channels, H, W)`
<!-- Hebrew: Ensure filter dimensions (out_channels, in_channels, H, W) -->

---

## Manual Convolution Calculation (Understanding the Math)

חישוב ידני של convolution חיוני להבנה עמוקה:
<!-- Hebrew: Manual convolution calculation is essential for deep understanding -->

```
Image (6×6):                      Kernel (3×3):
┌─────────────────────────┐      ┌─────────────────┐
│  1   2   3   4   5   6  │      │ 0.1  0.2  0.3  │
│  7   8   9  10  11  12  │      │ 0.4  0.5  0.6  │
│ 13  14 [15  16  17] 18  │      │ 0.7  0.8  0.9  │
│ 19  20 [21  22  23] 24  │      └─────────────────┘
│ 25  26 [27  28  29] 30  │
│ 31  32  33  34  35  36  │
└─────────────────────────┘

Output[row=2, col=2] =
    0.1×15 + 0.2×16 + 0.3×17 +    (top row)
    0.4×21 + 0.5×22 + 0.6×23 +    (middle row)
    0.7×27 + 0.8×28 + 0.9×29      (bottom row)
  = 1.5 + 3.2 + 5.1 + 8.4 + 11.0 + 13.8 + 18.9 + 22.4 + 26.1
  = 110.4
```

```python
# Verify in Python:
0.1*15 + 0.2*16 + 0.3*17 + 0.4*21 + 0.5*22 + 0.6*23 + 0.7*27 + 0.8*28 + 0.9*29
# Output: 110.4

# Same with PyTorch:
image = torch.arange(1, 37).reshape(1, 1, 6, 6).float()
kernel = torch.linspace(0.1, 0.9, 9).reshape(1, 1, 3, 3)
output = torch.nn.functional.conv2d(image, kernel, padding=0)
print(output)  # Includes 110.4 at position [0,0,2,2]
```

**⚠️ Key Insight:** The kernel "slides" over the image, computing element-wise multiplication and sum at each position. This is NOT matrix multiplication!

---

## Tensor Shapes Reference (CRITICAL!)

```python
# Image tensor: [Batch, Channels, Height, Width]
image = torch.arange(1, 37).reshape(1, 1, 6, 6).float()
#                                   ↑  ↑  ↑  ↑
#                                   B  C  H  W

# Filter tensor: [NumFilters, Channels, Height, Width]
filters = torch.ones(1, 1, 3, 3)
#                    ↑  ↑  ↑  ↑
#              OutCh InCh H  W

# Output: [Batch, NumFilters, H_out, W_out]
output = torch.nn.functional.conv2d(image, filters, padding=1)
# output.shape: [1, 1, 6, 6]

# Multiple filters example:
filters_3 = torch.randn(3, 1, 3, 3)  # 3 different filters
output = torch.nn.functional.conv2d(image, filters_3, padding=1)
# output.shape: [1, 3, 6, 6] - 3 feature maps!
```

**Common unsqueeze pattern:**
```python
# From 2D image (H, W) to 4D tensor (1, 1, H, W):
img_2d = torch.randn(28, 28)
img_4d = img_2d.unsqueeze(0).unsqueeze(0)
# Or equivalently:
img_4d = img_2d[None, None, :, :]
```

---

## Blur + Sharpen Combination (Course Pattern)

משלבים blur ואז sharpen לתוצאה נקייה יותר:
<!-- Hebrew: Combine blur then sharpen for cleaner result -->

```python
# Step 1: Blur to reduce noise
blur = torch.ones(3, 3, dtype=torch.float32) / 9
blur_4d = blur.reshape(1, 1, 3, 3)
blurred = F.conv2d(image, blur_4d, padding=1)

# Step 2: Sharpen to restore edges
sharpen = torch.tensor([
    [0, -1, 0],
    [-1, 5, -1],
    [0, -1, 0]
], dtype=torch.float32).reshape(1, 1, 3, 3)
result = F.conv2d(blurred, sharpen, padding=1)

# Threshold for clean edges:
clean_edges = (result > 0).float()
```

**Why this works:** Blur removes high-frequency noise, then sharpen enhances the remaining genuine edges.

---

## Complete FilterLib from Course

```python
FilterLib = {
    # Blur filters
    'blur': torch.ones(3, 3, dtype=torch.float32) / 9,
    'gaussian_blur': torch.tensor([
        [1, 2, 1],
        [2, 4, 2],
        [1, 2, 1]
    ], dtype=torch.float32) / 16,

    # Edge detection
    'edge_laplacian': torch.tensor([
        [0, -1, 0],
        [-1, 4, -1],
        [0, -1, 0]
    ], dtype=torch.float32),

    # Directional detection (simple)
    'vertical_line': torch.tensor([
        [1, -2, 1],
        [1, -2, 1],
        [1, -2, 1]
    ], dtype=torch.float32),
    'horizontal_line': torch.tensor([
        [1, 1, 1],
        [-2, -2, -2],
        [1, 1, 1]
    ], dtype=torch.float32),

    # Sobel (less noise-sensitive)
    'sobel_vertical': torch.tensor([
        [-1, 0, 1],
        [-2, 0, 2],
        [-1, 0, 1]
    ], dtype=torch.float32),
    'sobel_horizontal': torch.tensor([
        [-1, -2, -1],
        [0, 0, 0],
        [1, 2, 1]
    ], dtype=torch.float32),

    # Diagonal detection (from course)
    'diagonal_1': torch.tensor([
        [0, 1, 2],
        [-1, 0, 1],
        [-2, -1, 0]
    ], dtype=torch.float32),
    'diagonal_2': torch.tensor([
        [-2, -1, 0],
        [-1, 0, 1],
        [0, 1, 2]
    ], dtype=torch.float32),

    # Sharpen
    'sharpen': torch.tensor([
        [0, -1, 0],
        [-1, 5, -1],
        [0, -1, 0]
    ], dtype=torch.float32),
}

# Usage helper:
def apply_filter(image_4d, filter_name):
    """Apply filter from FilterLib to image."""
    filt = FilterLib[filter_name].reshape(1, 1, 3, 3)
    return F.conv2d(image_4d, filt, padding=1)
```

---

## Creating Synthetic Test Images (Course Pattern)

```python
H, W = 101, 101
image = torch.zeros(H, W, dtype=torch.float32)

# Create coordinate grid centered at (0,0)
h, w = torch.meshgrid(
    torch.linspace(-(H-1)/2, (H-1)/2, H),
    torch.linspace(-(W-1)/2, (W-1)/2, W),
    indexing='ij'
)

# Draw patterns:
# Horizontal lines
image[(w == 30) & (h > -40) & (h < 40)] = 1
image[(w == -30) & (h > -40) & (h < 40)] = 1

# Vertical lines
image[(w > -30) & (w < 30) & (h == -40)] = 1
image[(w > -30) & (w < 30) & (h == 40)] = 1

# Circle (using distance from center)
radius = 15
image[((w**2 + h**2) >= radius**2) & ((w**2 + h**2) <= (radius+1)**2)] = 1

# Diagonal lines
image[w == h] = 1   # Main diagonal
image[w == -h] = 1  # Anti-diagonal

# Filled square in center
image[(w >= -5) & (w <= 5) & (h >= -5) & (h <= 5)] = 1

# Visualize
plt.figure(figsize=(9, 9))
plt.imshow(image, cmap='gray')
plt.axis('off')
plt.show()
```

**Why synthetic images?** They help you understand exactly what each filter detects:
- Vertical edge filter → highlights vertical lines
- Diagonal filter → highlights diagonal lines
- No surprises from noise or texture

---

## Chaining Filters (torch.rot90)

```python
# Same filter, different orientations:
base_filter = torch.eye(3)  # Diagonal pattern

# Rotate 90 degrees
filter_90 = torch.rot90(base_filter, k=1)
filter_180 = torch.rot90(base_filter, k=2)
filter_270 = torch.rot90(base_filter, k=3)

# Apply to detect diagonals in different directions
output_45 = F.conv2d(image, base_filter[None, None], padding=1)
output_135 = F.conv2d(image, filter_90[None, None], padding=1)

# Combine for all-direction detection:
combined = torch.sqrt(output_45**2 + output_135**2)
```

### ⚠️ Key Insights from Course

1. **Applying same filter twice** amplifies the effect (e.g., blur twice = more blur)
2. **Sobel is better for noisy images** than simple edge detection
3. **Filter values must be float32** - integer tensors cause silent errors
4. **padding=1 for 3x3 kernels** preserves image size (Same padding)

---

## See Also

**Prerequisites**
- [Tensors Operations](../../pytorch-mastery/reference/tensors_operations.md) - PyTorch tensor fundamentals for filter operations
- [Training Fundamentals](../../deep-learning-core/reference/training_fundamentals.md) - Core deep learning concepts for understanding learned filters

**Related Concepts**
- [Data Foundations](../../data-pipeline/reference/data_foundations.md) - Data preparation and normalization principles
- [Feature Engineering](../../ml-fundamentals/reference/feature_engineering.md) - Classical feature extraction compared to CNN features
- [Debugging Tips](../../pytorch-mastery/reference/debugging_tips.md) - Debugging tensor shape and dtype issues

**Advanced Topics**
- [Transformer Architecture](../../transformers-llm/reference/transformer_architecture.md) - How attention replaced convolutions in some domains
- [BERT Fundamentals](../../transformers-llm/reference/bert_fundamentals.md) - Position encoding vs spatial structure in convolutions

**Within This Skill**
- [CNN Architectures](cnn_architectures.md) - Complete network architectures using convolutions
- [Image Preprocessing](image_preprocessing.md) - Preparing images for CNN input
- [Transfer Learning](transfer_learning.md) - Using pretrained convolutional networks
