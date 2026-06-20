# CHIO-Based Underwater Image Enhancement

## Project Overview

This project enhances underwater images using the Coronavirus Herd Immunity Optimizer (CHIO). The system automatically finds the best enhancement parameters and improves image visibility, brightness, and contrast.

The application also evaluates image quality using multiple metrics and stores the enhancement results in a MySQL database.

---

## Features

* Select images through a Tkinter GUI
* Underwater image enhancement using CHIO optimization
* Automatic parameter optimization (a, b, c, k)
* Quality evaluation using:

  * Entropy
  * Edge Count
  * UIQM
  * UCIQE
* Store enhancement results in MySQL
* Display original and enhanced images

---

## Technologies Used

* Python
* OpenCV
* NumPy
* Scikit-image
* Tkinter
* Pillow (PIL)
* MySQL
* Git & GitHub

---

## Project Workflow

1. Select an image using the GUI.
2. Convert the image from RGB to HSV.
3. Extract the V (brightness) channel.
4. Initialize CHIO population.
5. Optimize enhancement parameters (a, b, c, k).
6. Generate the enhanced image.
7. Calculate image quality metrics.
8. Store results in MySQL.
9. Display the enhanced image and metrics.

---

## Database Setup

Create a database:

```sql
CREATE DATABASE chio_project;
```

Create a table:

```sql
CREATE TABLE image_results (

id INT PRIMARY KEY AUTO_INCREMENT,

image_name VARCHAR(255),

a_value FLOAT,

b_value FLOAT,

c_value FLOAT,

k_value FLOAT,

entropy FLOAT,

edge_count INT,

uiqm FLOAT,

uciqe FLOAT,

fitness_score FLOAT,

created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP

);
```

---

## Installation

Install required packages:

```bash
pip install opencv-python numpy scikit-image pillow mysql-connector-python
```

---

## Run the Project

```bash
python chio.py
```

---

## Note

Create a `config.py` file locally and add your MySQL credentials.

Do not upload `config.py` to GitHub.

---

## Author

G. Venkata Vinay Babu
