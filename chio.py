import cv2
import numpy as np
import math
from tkinter import Tk, Button, Label, filedialog
from skimage.filters import sobel
from PIL import Image, ImageTk
import matplotlib.pyplot as plt
import os

import mysql.connector
from config import DB_HOST, DB_USER, DB_PASSWORD, DB_NAME

# ---------------- CHIO PARAMETERS ----------------
Max_Iter = 100
HIS = 30

# -------------------- Datbase connection------------------

conn = mysql.connector.connect(
    host=DB_HOST,
    user=DB_USER,
    password=DB_PASSWORD,
    database=DB_NAME
)

cursor = conn.cursor()
 
# ---------------- FITNESS FUNCTION ----------------
def fitness_function(image):
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    norm_gray = gray / 255.0
    entropy = -np.sum(norm_gray * np.log2(norm_gray + 1e-6))
    edge_map = sobel(gray)
    edge_count = np.count_nonzero(edge_map > 0.1)
    edge_strength = np.sum(edge_map)
    M, N = gray.shape
    score = math.log(math.log(edge_strength + 1)) * (edge_count / (M * N)) * entropy
    return score, entropy, edge_count

# ---------------- ENHANCEMENT FUNCTION ----------------
def enhance_image_channel(channel, a, b, c, k):
    m = cv2.blur(channel, (3, 3))
    sigma = cv2.blur((channel - m) ** 2, (3, 3)) ** 0.5
    D = np.mean(channel)
    output = ((k * D) / (sigma + b)) * (channel - c * m) + (m ** a)
    return np.clip(output, 0, 255).astype(np.uint8)

# ---------------- INITIAL POPULATION ----------------
def initialize_population(size):
    population = []
    for _ in range(size):
        a = np.random.uniform(0.5, 1.5)
        b = np.random.uniform(1, 50)
        c = np.random.uniform(0, 1)
        k = np.random.uniform(0.5, 1.5)
        population.append((a, b, c, k))
    return population

# ---------------- CHIO OPTIMIZATION ----------------
def CHIO_optimize(hsv_v, hsv_h, hsv_s):
    population = initialize_population(HIS)
    best_params = population[0]
    best_fitness = -np.inf

    for _ in range(Max_Iter):
        for a, b, c, k in population:
            ev = enhance_image_channel(hsv_v.astype(np.float32), a, b, c, k)
            hsv = cv2.merge([hsv_h, hsv_s, ev])
            rgb = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
            score, _, _ = fitness_function(rgb)
            if score > best_fitness:
                best_fitness = score
                best_params = (a, b, c, k)

    return best_params

# ---------------- GUI FUNCTIONS ----------------

# ---------------- IMAGE DISPLAY FUNCTION ----------------
def show_image(img, label):

    img = Image.fromarray(img)

    img = img.resize((260, 260))

    imgtk = ImageTk.PhotoImage(img)

    label.imgtk = imgtk

    label.configure(image=imgtk)




def select_image():

    global input_img, hsv_h, hsv_s, hsv_v, path

    path = filedialog.askopenfilename(
        filetypes=[("Image Files", "*.png *.jpg *.jpeg *.bmp")]
    )

    if not path:
        return

    input_img = cv2.imread(path)

    input_img = cv2.cvtColor(
        input_img,
        cv2.COLOR_BGR2RGB
    )

    hsv = cv2.cvtColor(
        input_img,
        cv2.COLOR_RGB2HSV
    )

    hsv_h, hsv_s, hsv_v = cv2.split(hsv)

    show_image(input_img, original_label)

def calculate_uiqm(image):
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

    # Contrast term
    con = np.std(gray)

    # Sharpness term
    edges = sobel(gray)
    sharpness = np.mean(edges)

    # Colorfulness term
    rg = image[:, :, 0] - image[:, :, 1]
    yb = 0.5 * (image[:, :, 0] + image[:, :, 1]) - image[:, :, 2]

    colorfulness = np.std(rg) + np.std(yb)

    uiqm = (0.0282 * colorfulness) + \
           (0.2953 * sharpness) + \
           (3.5753 * con)

    return uiqm

def calculate_uciqe(image):

    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
    L, A, B = cv2.split(lab)
    chroma = np.sqrt(A.astype(np.float32)**2 + B.astype(np.float32)**2)
    sigma_c = np.std(chroma)
    con_l = np.std(L)
    saturation = chroma / np.sqrt(chroma**2 + L.astype(np.float32)**2 + 1e-6)
    mu_s = np.mean(saturation)

    uciqe = (0.4680 * sigma_c) + \
            (0.2745 * con_l) + \
            (0.2576 * mu_s)

    return uciqe


def save_results(image_name, params, metrics):

    query = """
    INSERT INTO image_results(
        image_name,
        a_value,
        b_value,
        c_value,
        k_value,
        entropy,
        edge_count,
        uiqm,
        uciqe,
        fitness_score
    )
    VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
    """

    values = (image_name, *params, *metrics)

    cursor.execute(query, values)

    conn.commit()

def enhance_image():

    # Enhancement

    a, b, c, k = CHIO_optimize(
        hsv_v, hsv_h, hsv_s
    )

    enhanced_v = enhance_image_channel(
        hsv_v.astype(np.float32),
        a, b, c, k
    )

    enhanced = cv2.cvtColor(

        cv2.merge([
            hsv_h,
            hsv_s,
            enhanced_v
        ]),

        cv2.COLOR_HSV2RGB

    )

    show_image(
        enhanced,
        enhanced_label
    )

    # Metrics

    _, entropy_orig, edges_orig = fitness_function(input_img)

    score_enh, entropy_enh, edges_enh = fitness_function(enhanced)

    uiqm_orig = calculate_uiqm(input_img)

    uciqe_orig = calculate_uciqe(input_img)

    uiqm = calculate_uiqm(enhanced)

    uciqe = calculate_uciqe(enhanced)

    metrics_text = (

        f"Original Entropy : {entropy_orig:.2f}\n"

        f"Original Edges : {edges_orig}\n\n"

        f"Enhanced Entropy : {entropy_enh:.2f}\n"

        f"Enhanced Edges : {edges_enh}\n"

        f"Fitness Score : {score_enh:.4f}\n"

        f"UIQM : {uiqm:.2f}\n"

        f"UCIQE : {uciqe:.2f}"

    )

    metrics_label.config(text=metrics_text)

    # MySQL

    image_name = os.path.basename(path)
    params = (a, b, c, k)

    metrics = (
        entropy_enh,
        edges_enh,
        uiqm,
        uciqe,
        score_enh
    )

    save_results(
        image_name,
        params,
        metrics
    )

    # ---------------- Graph ----------------
    plt.figure(figsize=(8, 5))

    categories = [
        "Entropy",
        "Edges",
        "UIQM",
        "UCIQE",
        
    ]

    original_values = [
        entropy_orig,
        edges_orig,
        uiqm_orig,
        uciqe_orig
        
    ]

    enhanced_values = [
        entropy_enh,
        edges_enh,
        uiqm,
        uciqe
       
    ]

    x = np.arange(len(categories))

    width = 0.35

    plt.bar(x - width/2, original_values, width, label='Original')
    plt.bar(x + width/2, enhanced_values, width, label='Enhanced')

    plt.xticks(x, categories)

    plt.title("Original vs Enhanced Metrics")

    plt.legend()

    plt.tight_layout()

    plt.show()
# ---------------- GUI LAYOUT ----------------
root = Tk()
root.title("CHIO-Based Underwater Image Enhancement")

Button(root, text="Select Image", width=20, command=select_image).grid(row=0, column=0, pady=10)
Button(root, text="Enhance Image", width=20, command=enhance_image).grid(row=0, column=1, pady=10)

original_label = Label(root)
original_label.grid(row=1, column=0, padx=10)

enhanced_label = Label(root)
enhanced_label.grid(row=1, column=1, padx=10)
metrics_label = Label(root, text="", justify="left", font=("Arial", 10))
metrics_label.grid(row=2, column=0, columnspan=2, pady=10)
root.mainloop()





