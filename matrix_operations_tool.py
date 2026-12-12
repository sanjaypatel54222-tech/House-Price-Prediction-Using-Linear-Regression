import tkinter as tk
from tkinter import messagebox
import numpy as np


# --------------------------------
# MATRIX OPERATIONS FUNCTIONS
# --------------------------------

def get_matrix(text):
    try:
        rows = text.strip().split("\n")

        matrix = []

        for row in rows:
            values = list(map(float, row.split()))
            matrix.append(values)

        # Check equal number of columns
        if not matrix or any(len(row) != len(matrix[0]) for row in matrix):
            raise ValueError("All rows must have equal columns.")

        return np.array(matrix)

    except ValueError as e:
        raise ValueError("Invalid matrix! Enter numbers separated by spaces.")


# --------------------------------
# DISPLAY RESULT
# --------------------------------

def display_result(result, operation):

    result_text.delete("1.0", tk.END)

    result_text.insert(
        tk.END,
        f"Operation: {operation}\n\n"
    )

    if isinstance(result, np.ndarray):
        result_text.insert(
            tk.END,
            str(result)
        )
    else:
        result_text.insert(
            tk.END,
            str(result)
        )


# --------------------------------
# MATRIX ADDITION
# --------------------------------

def addition():

    try:
        A = get_matrix(matrix1_entry.get("1.0", tk.END))
        B = get_matrix(matrix2_entry.get("1.0", tk.END))

        if A.shape != B.shape:
            messagebox.showerror(
                "Error",
                "Matrices must have the same dimensions!"
            )
            return

        result = np.add(A, B)

        display_result(result, "Matrix Addition")

    except ValueError as e:
        messagebox.showerror("Input Error", str(e))


# --------------------------------
# MATRIX SUBTRACTION
# --------------------------------

def subtraction():

    try:
        A = get_matrix(matrix1_entry.get("1.0", tk.END))
        B = get_matrix(matrix2_entry.get("1.0", tk.END))

        if A.shape != B.shape:
            messagebox.showerror(
                "Error",
                "Matrices must have the same dimensions!"
            )
            return

        result = np.subtract(A, B)

        display_result(result, "Matrix Subtraction")

    except ValueError as e:
        messagebox.showerror("Input Error", str(e))


# --------------------------------
# MATRIX MULTIPLICATION
# --------------------------------

def multiplication():

    try:
        A = get_matrix(matrix1_entry.get("1.0", tk.END))
        B = get_matrix(matrix2_entry.get("1.0", tk.END))

        if A.shape[1] != B.shape[0]:
            messagebox.showerror(
                "Error",
                "Columns of Matrix A must equal rows of Matrix B!"
            )
            return

        result = np.matmul(A, B)

        display_result(result, "Matrix Multiplication")

    except ValueError as e:
        messagebox.showerror("Input Error", str(e))


# --------------------------------
# MATRIX TRANSPOSE
# --------------------------------

def transpose():

    try:
        A = get_matrix(matrix1_entry.get("1.0", tk.END))

        result = np.transpose(A)

        display_result(result, "Matrix Transpose (A)")

    except ValueError as e:
        messagebox.showerror("Input Error", str(e))


# --------------------------------
# MATRIX DETERMINANT
# --------------------------------

def determinant():

    try:
        A = get_matrix(matrix1_entry.get("1.0", tk.END))

        if A.shape[0] != A.shape[1]:
            messagebox.showerror(
                "Error",
                "Determinant requires a square matrix!"
            )
            return

        result = np.linalg.det(A)

        display_result(
            round(float(result), 2),
            "Matrix Determinant (A)"
        )

    except ValueError as e:
        messagebox.showerror("Input Error", str(e))


# --------------------------------
# CLEAR ALL DATA
# --------------------------------

def clear_all():

    matrix1_entry.delete("1.0", tk.END)
    matrix2_entry.delete("1.0", tk.END)
    result_text.delete("1.0", tk.END)


# --------------------------------
# MAIN GUI WINDOW
# --------------------------------

root = tk.Tk()

root.title("Matrix Operations Tool")
root.geometry("750x750")
root.configure(bg="#2F2F2F")

# Heading
title = tk.Label(
    root,
    text="MATRIX OPERATIONS TOOL",
    font=("Arial", 22, "bold"),
    bg="#2F2F2F",
    fg="white"
)

title.pack(pady=15)


# --------------------------------
# MATRIX INPUT SECTION
# --------------------------------

input_frame = tk.Frame(
    root,
    bg="#2F2F2F"
)

input_frame.pack(pady=10)


# Matrix A
tk.Label(
    input_frame,
    text="Enter Matrix A:",
    font=("Arial", 12, "bold"),
    bg="#2F2F2F",
    fg="white"
).grid(row=0, column=0, padx=15, pady=5)

matrix1_entry = tk.Text(
    input_frame,
    height=5,
    width=25,
    font=("Arial", 12),
    bg="#444444",
    fg="white",
    insertbackground="white"
)

matrix1_entry.grid(row=1, column=0, padx=15)


# Matrix B
tk.Label(
    input_frame,
    text="Enter Matrix B:",
    font=("Arial", 12, "bold"),
    bg="#2F2F2F",
    fg="white"
).grid(row=0, column=1, padx=15, pady=5)

matrix2_entry = tk.Text(
    input_frame,
    height=5,
    width=25,
    font=("Arial", 12),
    bg="#444444",
    fg="white",
    insertbackground="white"
)

matrix2_entry.grid(row=1, column=1, padx=15)


# --------------------------------
# OPERATION BUTTONS
# --------------------------------

button_frame = tk.Frame(
    root,
    bg="#2F2F2F"
)

button_frame.pack(pady=20)


def create_button(text, command, row, column):

    button = tk.Button(
        button_frame,
        text=text,
        command=command,
        font=("Arial", 11, "bold"),
        bg="#007ACC",
        fg="white",
        width=18,
        height=2,
        cursor="hand2"
    )

    button.grid(
        row=row,
        column=column,
        padx=8,
        pady=8
    )


create_button("Addition (+)", addition, 0, 0)

create_button("Subtraction (-)", subtraction, 0, 1)

create_button("Multiplication (*)", multiplication, 1, 0)

create_button("Transpose (A)", transpose, 1, 1)

create_button("Determinant (A)", determinant, 2, 0)

create_button("Clear All", clear_all, 2, 1)


# --------------------------------
# RESULT SECTION
# --------------------------------

tk.Label(
    root,
    text="RESULT",
    font=("Arial", 16, "bold"),
    bg="#2F2F2F",
    fg="white"
).pack(pady=10)


result_text = tk.Text(
    root,
    height=12,
    width=65,
    font=("Consolas", 13),
    bg="#444444",
    fg="#00FF99",
    insertbackground="white"
)

result_text.pack(pady=10)


# --------------------------------
# FOOTER
# --------------------------------

footer = tk.Label(
    root,
    text="Developed using Python, Tkinter and NumPy",
    font=("Arial", 10),
    bg="#2F2F2F",
    fg="lightgray"
)

footer.pack(pady=10)


# RUN APPLICATION
root.mainloop()
