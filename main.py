# =============================================================================
# main.py  –  UI/UX improved version
# Core logic untouched: register.py / train.py / recognize.py / db.py
# =============================================================================

import tkinter as tk
from tkinter import ttk, messagebox
import threading
import os
import pandas as pd
from datetime import datetime

from register  import register_user
from train     import train_model
from recognize import run_recognition
from db        import get_all_attendance

# ─── colour palette ──────────────────────────────────────────────────────────
BG        = "#0f0f1a"      # main background
CARD      = "#1a1a2e"      # card / panel background
BORDER    = "#2a2a45"      # subtle border
ACCENT1   = "#6c63ff"      # purple  – primary action
ACCENT2   = "#00d4aa"      # teal    – success / start
ACCENT3   = "#ff6b6b"      # red     – stop / danger
ACCENT4   = "#ffa726"      # amber   – train
TEXT      = "#e8e8f0"      # primary text
TEXT_DIM  = "#7070a0"      # dimmed text
LOG_BG    = "#121220"      # log area background

# ─── global state ────────────────────────────────────────────────────────────
stop_event   = threading.Event()
cam_running  = False


# =============================================================================
# helpers
# =============================================================================

def run_in_thread(func, *args):
    t = threading.Thread(target=func, args=args, daemon=True)
    t.start()


def log(message: str, level: str = "info"):
    """Append colour-coded message to the log panel."""
    tag_map = {"info": "info", "success": "success", "error": "error", "warn": "warn"}
    tag = tag_map.get(level, "info")
    ts  = datetime.now().strftime("%H:%M:%S")

    log_box.config(state=tk.NORMAL)
    log_box.insert(tk.END, f"[{ts}] ", "dim")
    log_box.insert(tk.END, message + "\n", tag)
    log_box.see(tk.END)
    log_box.config(state=tk.DISABLED)


def set_camera_status(running: bool):
    global cam_running
    cam_running = running
    if running:
        cam_dot.config(text="● CAMERA ON", fg=ACCENT2)
        btn_start.config(state=tk.DISABLED)
        btn_stop.config(state=tk.NORMAL)
        _set_step(3, "active")
    else:
        cam_dot.config(text="● CAMERA OFF", fg=ACCENT3)
        btn_start.config(state=tk.NORMAL)
        btn_stop.config(state=tk.DISABLED)
        _set_step(3, "idle")


# =============================================================================
# step indicator helpers
# =============================================================================

STEP_LABELS  = {}   # step_num → label widget
STEP_CIRCLES = {}   # step_num → canvas widget


def _set_step(step: int, state: str):
    """state: 'idle' | 'active' | 'done'"""
    colors = {"idle": TEXT_DIM, "active": ACCENT1, "done": ACCENT2}
    color  = colors.get(state, TEXT_DIM)
    if step in STEP_CIRCLES:
        STEP_CIRCLES[step].config(fg=color)
    if step in STEP_LABELS:
        STEP_LABELS[step].config(fg=color)


# =============================================================================
# button callbacks  (logic unchanged)
# =============================================================================

def on_register():
    popup = tk.Toplevel(root)
    popup.title("Register New User")
    popup.geometry("380x200")
    popup.resizable(False, False)
    popup.configure(bg=CARD)
    popup.grab_set()

    # centre the popup over the main window
    popup.transient(root)
    root.update_idletasks()
    x = root.winfo_x() + (root.winfo_width()  - 380) // 2
    y = root.winfo_y() + (root.winfo_height() - 200) // 2
    popup.geometry(f"+{x}+{y}")

    tk.Label(popup, text="Register New User",
             font=("Segoe UI", 13, "bold"), bg=CARD, fg=TEXT).pack(pady=(18, 4))
    tk.Label(popup, text="Enter the person's full name",
             font=("Segoe UI", 9), bg=CARD, fg=TEXT_DIM).pack()

    name_var = tk.StringVar()
    entry = tk.Entry(popup, textvariable=name_var,
                     font=("Segoe UI", 11), width=28,
                     bg="#252540", fg=TEXT, insertbackground=TEXT,
                     relief=tk.FLAT, bd=6)
    entry.pack(pady=12, ipady=4)
    entry.focus()

    def start_capture():
        name = name_var.get().strip()
        if not name:
            messagebox.showwarning("Missing Name", "Please enter a name.", parent=popup)
            return
        popup.destroy()
        _set_step(1, "active")
        log(f"Registering '{name}' — webcam opening…")
        def _reg_done():
            register_user(name)
            root.after(0, lambda: _set_step(1, "done"))
            root.after(0, lambda: log(f"'{name}' registered. Now click Train Model.", "success"))
        run_in_thread(_reg_done)

    tk.Button(popup, text="  Start Capture  ", command=start_capture,
              bg=ACCENT1, fg="white", font=("Segoe UI", 10, "bold"),
              relief=tk.FLAT, cursor="hand2", bd=0, padx=10, pady=6).pack()


def on_train():
    _set_step(2, "active")
    log("Training model — encoding faces, please wait…")
    def _train_done():
        train_model()
        root.after(0, lambda: _set_step(2, "done"))
        root.after(0, lambda: log("Training complete! Ready to start attendance.", "success"))
    run_in_thread(_train_done)


def on_start():
    global stop_event
    stop_event = threading.Event()
    log("Starting recognition — camera window opening…")
    set_camera_status(True)
    def _recog():
        run_recognition(stop_event)
        root.after(0, lambda: set_camera_status(False))
        root.after(0, lambda: log("Session ended. Attendance saved.", "success"))
    run_in_thread(_recog)


def on_stop():
    stop_event.set()
    log("Stop signal sent — camera closing…", "warn")


def on_view_attendance():
    records = get_all_attendance()
    if not records:
        messagebox.showinfo("No Records",
                            "No attendance records found yet.\nRun the attendance system first.")
        return

    win = tk.Toplevel(root)
    win.title("Attendance Records")
    win.geometry("640x460")
    win.configure(bg=CARD)
    win.resizable(True, True)
    win.transient(root)

    # header
    hdr = tk.Frame(win, bg=ACCENT1, pady=10)
    hdr.pack(fill=tk.X)
    tk.Label(hdr, text="Attendance Records", font=("Segoe UI", 13, "bold"),
             bg=ACCENT1, fg="white").pack(side=tk.LEFT, padx=16)
    df   = pd.DataFrame(records)
    count_lbl = tk.Label(hdr, text=f"Total: {len(df)} entries",
                         font=("Segoe UI", 9), bg=ACCENT1, fg="#ddd")
    count_lbl.pack(side=tk.RIGHT, padx=16)

    # search bar
    search_frame = tk.Frame(win, bg=CARD, pady=6)
    search_frame.pack(fill=tk.X, padx=12)
    tk.Label(search_frame, text="Search:", font=("Segoe UI", 9),
             bg=CARD, fg=TEXT_DIM).pack(side=tk.LEFT)
    search_var = tk.StringVar()
    search_entry = tk.Entry(search_frame, textvariable=search_var,
                            font=("Segoe UI", 10), width=22,
                            bg="#252540", fg=TEXT, insertbackground=TEXT,
                            relief=tk.FLAT, bd=4)
    search_entry.pack(side=tk.LEFT, padx=6, ipady=2)

    # treeview table
    cols = list(df.columns)
    tree_frame = tk.Frame(win, bg=CARD)
    tree_frame.pack(fill=tk.BOTH, expand=True, padx=12, pady=6)

    style = ttk.Style()
    style.theme_use("clam")
    style.configure("Att.Treeview",
                    background="#1c1c30", foreground=TEXT,
                    fieldbackground="#1c1c30", rowheight=28,
                    font=("Segoe UI", 10))
    style.configure("Att.Treeview.Heading",
                    background=BORDER, foreground=TEXT,
                    font=("Segoe UI", 10, "bold"), relief="flat")
    style.map("Att.Treeview", background=[("selected", ACCENT1)])

    tree = ttk.Treeview(tree_frame, columns=cols, show="headings",
                        style="Att.Treeview")
    for col in cols:
        tree.heading(col, text=col.upper())
        tree.column(col, anchor=tk.CENTER, width=140)

    vsb = ttk.Scrollbar(tree_frame, orient="vertical", command=tree.yview)
    tree.configure(yscrollcommand=vsb.set)
    vsb.pack(side=tk.RIGHT, fill=tk.Y)
    tree.pack(fill=tk.BOTH, expand=True)

    def populate(filter_text=""):
        tree.delete(*tree.get_children())
        for _, row in df.iterrows():
            values = list(row)
            if filter_text.lower() in " ".join(str(v) for v in values).lower():
                tree.insert("", tk.END, values=values)

    def on_search(*_):
        populate(search_var.get())

    search_var.trace_add("write", on_search)
    populate()

    # footer: export button
    foot = tk.Frame(win, bg=CARD, pady=8)
    foot.pack(fill=tk.X)
    tk.Label(foot, text=f"Database: attendance.db  |  CSV: attendance.csv",
             font=("Segoe UI", 8), bg=CARD, fg=TEXT_DIM).pack(side=tk.LEFT, padx=14)


# =============================================================================
# build window
# =============================================================================

root = tk.Tk()
root.title("Face Recognition Attendance System")
root.geometry("560x680")
root.resizable(False, False)
root.configure(bg=BG)

# ── header ────────────────────────────────────────────────────────────────────
header = tk.Frame(root, bg=ACCENT1, pady=0)
header.pack(fill=tk.X)

tk.Label(header, text="Face Recognition",
         font=("Segoe UI", 18, "bold"), bg=ACCENT1, fg="white").pack(pady=(16, 0))
tk.Label(header, text="Attendance Management System",
         font=("Segoe UI", 10), bg=ACCENT1, fg="#dde").pack(pady=(0, 4))

# live clock
clock_lbl = tk.Label(header, text="", font=("Segoe UI", 9),
                     bg=ACCENT1, fg="#ccd")
clock_lbl.pack(pady=(0, 12))

def _tick():
    clock_lbl.config(text=datetime.now().strftime("%A, %d %B %Y   %H : %M : %S"))
    root.after(1000, _tick)
_tick()

# ── step guide ────────────────────────────────────────────────────────────────
step_frame = tk.Frame(root, bg=CARD, pady=12)
step_frame.pack(fill=tk.X, padx=16, pady=(14, 0))

steps = [
    (1, "STEP 1", "Register Users"),
    (2, "STEP 2", "Train Model"),
    (3, "STEP 3", "Take Attendance"),
]

for i, (num, title, sub) in enumerate(steps):
    col_frame = tk.Frame(step_frame, bg=CARD)
    col_frame.grid(row=0, column=i*2, padx=10)

    circle = tk.Label(col_frame, text=f"  {num}  ",
                      font=("Segoe UI", 13, "bold"), bg=CARD, fg=TEXT_DIM)
    circle.pack()
    STEP_CIRCLES[num] = circle

    tk.Label(col_frame, text=title,
             font=("Segoe UI", 8, "bold"), bg=CARD, fg=TEXT_DIM).pack()
    lbl = tk.Label(col_frame, text=sub,
                   font=("Segoe UI", 8), bg=CARD, fg=TEXT_DIM)
    lbl.pack()
    STEP_LABELS[num] = lbl

    if i < len(steps) - 1:
        tk.Label(step_frame, text="›", font=("Segoe UI", 20),
                 bg=CARD, fg=BORDER).grid(row=0, column=i*2+1, padx=4)

step_frame.grid_columnconfigure((0, 2, 4), weight=1)

# ── divider ───────────────────────────────────────────────────────────────────
tk.Frame(root, bg=BORDER, height=1).pack(fill=tk.X, padx=16, pady=10)

# ── buttons ───────────────────────────────────────────────────────────────────
btn_frame = tk.Frame(root, bg=BG)
btn_frame.pack(pady=4)

def make_btn(parent, text, cmd, color, row, col, colspan=1):
    b = tk.Button(parent, text=text, command=cmd,
                  bg=color, fg="white" if color != "#2a2a45" else TEXT_DIM,
                  font=("Segoe UI", 10, "bold"),
                  relief=tk.FLAT, cursor="hand2",
                  activebackground=color, activeforeground="white",
                  bd=0, padx=14, pady=10, width=22)
    b.grid(row=row, column=col, columnspan=colspan,
           padx=8, pady=5, sticky="ew")

    # hover effect
    def _on(e): b.config(bg=_lighten(color))
    def _off(e): b.config(bg=color)
    b.bind("<Enter>", _on)
    b.bind("<Leave>", _off)
    return b

def _lighten(hex_color):
    """Return a slightly lighter version of a hex colour."""
    try:
        r = min(255, int(hex_color[1:3], 16) + 30)
        g = min(255, int(hex_color[3:5], 16) + 30)
        b = min(255, int(hex_color[5:7], 16) + 30)
        return f"#{r:02x}{g:02x}{b:02x}"
    except Exception:
        return hex_color

make_btn(btn_frame, "Register New User",        on_register, ACCENT1, 0, 0)
make_btn(btn_frame, "Train Model",              on_train,    ACCENT4, 1, 0)

btn_start = tk.Button(btn_frame, text="Start Attendance Camera", command=on_start,
                      bg=ACCENT2, fg="#0f1a17",
                      font=("Segoe UI", 10, "bold"),
                      relief=tk.FLAT, cursor="hand2",
                      activebackground=ACCENT2, bd=0,
                      padx=14, pady=10, width=22)
btn_start.grid(row=2, column=0, padx=8, pady=5, sticky="ew")

btn_stop = tk.Button(btn_frame, text="Stop Camera", command=on_stop,
                     bg=ACCENT3, fg="white",
                     font=("Segoe UI", 10, "bold"),
                     relief=tk.FLAT, cursor="hand2",
                     activebackground=ACCENT3, bd=0,
                     state=tk.DISABLED,
                     padx=14, pady=10, width=22)
btn_stop.grid(row=3, column=0, padx=8, pady=5, sticky="ew")

make_btn(btn_frame, "View Attendance Records",  on_view_attendance, "#5c5fa8", 4, 0)
make_btn(btn_frame, "Exit",                     root.destroy,       "#2a2a45", 5, 0)

# ── camera status badge ───────────────────────────────────────────────────────
status_bar = tk.Frame(root, bg=BG)
status_bar.pack(fill=tk.X, padx=20, pady=(6, 0))
cam_dot = tk.Label(status_bar, text="● CAMERA OFF",
                   font=("Segoe UI", 9, "bold"), bg=BG, fg=ACCENT3)
cam_dot.pack(side=tk.LEFT)

# ── log panel ─────────────────────────────────────────────────────────────────
log_header = tk.Frame(root, bg=BG)
log_header.pack(fill=tk.X, padx=20, pady=(8, 2))
tk.Label(log_header, text="Activity Log",
         font=("Segoe UI", 9, "bold"), bg=BG, fg=TEXT_DIM).pack(side=tk.LEFT)

log_box = tk.Text(root, height=9,
                  font=("Consolas", 9),
                  bg=LOG_BG, fg=TEXT,
                  relief=tk.FLAT, bd=0,
                  state=tk.DISABLED,
                  insertbackground=TEXT,
                  selectbackground=ACCENT1)
log_box.pack(fill=tk.BOTH, padx=16, pady=(0, 16))

# colour tags for log levels
log_box.tag_config("info",    foreground="#9090d0")
log_box.tag_config("success", foreground=ACCENT2)
log_box.tag_config("error",   foreground=ACCENT3)
log_box.tag_config("warn",    foreground=ACCENT4)
log_box.tag_config("dim",     foreground=TEXT_DIM)

# ── scrollbar for log ─────────────────────────────────────────────────────────
log_scroll = ttk.Scrollbar(root, command=log_box.yview)
log_box.config(yscrollcommand=log_scroll.set)

# ── welcome messages ──────────────────────────────────────────────────────────
log("Welcome to Face Recognition Attendance System", "success")
log("Step 1 → Register users with webcam")
log("Step 2 → Train model to encode faces")
log("Step 3 → Start camera to mark attendance")

root.mainloop()
