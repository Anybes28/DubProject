"""One video timeline: playhead + independently draggable IN/OUT handles."""
import tkinter as tk
from .project import timestamp


class RangeTimeline(tk.Canvas):
    def __init__(self, parent, position, start, end, on_seek, on_range):
        super().__init__(parent, height=92, bg="#10151f", highlightthickness=0, takefocus=True)
        self.position, self.start, self.end = position, start, end
        self.on_seek, self.on_range = on_seek, on_range
        self.duration, self.dragging = 1.0, None
        self.enabled = True
        self.view_start, self.view_end = 0.0, 1.0
        self.bind("<Configure>", lambda event: self.redraw())
        self.bind("<ButtonPress-1>", self.press)
        self.bind("<B1-Motion>", self.motion)
        self.bind("<ButtonRelease-1>", self.release)
        for variable in (position, start, end):
            variable.trace_add("write", lambda *args: self.redraw())

    def configure_duration(self, duration):
        self.duration = max(.001, duration)
        self.view_start, self.view_end = 0.0, self.duration
        self.redraw()

    def zoom_range(self):
        margin = max(1.0, (self.end.get()-self.start.get())*.1)
        self.view_start = max(0, self.start.get()-margin)
        self.view_end = min(self.duration, self.end.get()+margin)
        self.redraw()

    def full_view(self):
        self.view_start, self.view_end = 0.0, self.duration
        self.redraw()

    def x(self, seconds):
        return 14+max(0, min(1, (seconds-self.view_start)/max(.001, self.view_end-self.view_start)))*max(1, self.winfo_width()-28)

    def seconds(self, x):
        return max(self.view_start, min(self.view_end, self.view_start+(x-14)/max(1, self.winfo_width()-28)*(self.view_end-self.view_start)))

    def redraw(self):
        if not self.winfo_exists():
            return
        self.delete("all")
        width = self.winfo_width()
        a, b, p = self.x(self.start.get()), self.x(self.end.get()), self.x(self.position.get())
        self.create_rectangle(14, 33, max(15, width-14), 55, fill="#263547", outline="")
        self.create_rectangle(a, 33, b, 55, fill="#316659", outline="")
        for x, label in ((a, "ОТ"), (b, "ДО")):
            self.create_polygon(x-7, 18, x+7, 18, x+7, 28, x, 35, x-7, 28, fill="#85e2bd", tags=label)
            self.create_line(x, 32, x, 59, fill="#85e2bd", width=2)
        self.create_line(p, 31, p, 60, fill="#f4c578", width=2)
        self.create_polygon(p-5, 65, p+5, 65, p, 59, fill="#f4c578")
        self.create_text(14, 4, text=f"ОТ {timestamp(self.start.get())}", anchor="nw", fill="#85e2bd", font=("Segoe UI", 9))
        self.create_text(max(15, width-14), 4, text=f"ДО {timestamp(self.end.get())}", anchor="ne", fill="#85e2bd", font=("Segoe UI", 9))
        self.create_text(14, 78, text=timestamp(self.view_start), anchor="w", fill="#9baec3")
        self.create_text(max(15, width-14), 78, text=timestamp(self.view_end), anchor="e", fill="#9baec3")

    def press(self, event):
        if not self.enabled:
            return
        self.focus_set()
        if event.y <= 35:
            distances = [(abs(event.x-self.x(self.start.get())), "От"), (abs(event.x-self.x(self.end.get())), "До")]
            distance, edge = min(distances)
            self.dragging = edge if distance <= 16 else "position"
        else:
            self.dragging = "position"
        self.motion(event)

    def motion(self, event):
        if not self.enabled:
            return
        value = self.seconds(event.x)
        if self.dragging == "position":
            self.position.set(value)
            self.on_seek()
        elif self.dragging:
            gap = min(.05, self.duration/100)
            if self.dragging == "От":
                self.start.set(min(value, max(0, self.end.get()-gap)))
            else:
                self.end.set(max(value, min(self.duration, self.start.get()+gap)))
            self.on_range(self.dragging)

    def release(self, event):
        self.motion(event)
        self.dragging = None
