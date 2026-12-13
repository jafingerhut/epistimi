#! /usr/bin/env python3

# To use this, run this command from a terminal where the bokeh Python
# package has been installed.
#
# bokeh serve --show drag_relvel.py
#
# It should run until you terminate it, e.g. by typing Ctrl-C in the
# terminal.

import math
import numpy as np
import time

import bokeh.plotting as plotting
import bokeh.models as models
import bokeh.events as events
import bokeh.layouts as layouts
import bokeh.palettes as palettes

import relvel3 as rv3

start_time = time.monotonic()

notification_msg = ""

# Initial two vectors
# Initial position of the movable point.
x1, y1 = 0.0, 0.3
x2, y2 = 0.5, 0.0

v =      np.array([0.0, 0.5, 0.0])
uprime = np.array([0.3, 0.0, 0.0])

v_plus_uprime = v + uprime

v_oplus_uprime = rv3.add(rv3.c * v, rv3.c * uprime) / rv3.c

movable_points = models.ColumnDataSource(data=dict(
    x=[v[0], uprime[0]],
    y=[v[1], uprime[1]],
    label=["v", "u'"],
))

idx_to_point = [v, uprime]
idx_to_point_name = ["v", "uprime"]

movable_labels = models.ColumnDataSource(data=dict(
    x=[v[0], uprime[0], v_plus_uprime[0], v_oplus_uprime[0]],
    y=[v[1], uprime[1], v_plus_uprime[1], v_oplus_uprime[1]],
    label=["v", "u'", "v+u'", "v++u'"],
))

# Create the figure.
p = plotting.figure(
    width=650,
    height=650,
    x_range=(-1.5, 1.5),
    y_range=(-1.5, 1.5),
    tools="",
    toolbar_location=None,
    title="Click and drag any red point",
)

p.xaxis.axis_label = "x"
p.yaxis.axis_label = "y"

color_name_to_colorcode = {
    "red": palettes.Set1[9][0],
    "blue": palettes.Set1[9][1],
    "green": palettes.Set1[9][2],
    "purple": palettes.Set1[9][3],
    "orange": palettes.Set1[9][4],
    "yellow": palettes.Set1[9][5],
    "brown": palettes.Set1[9][6],
    "pink": palettes.Set1[9][7],
    "grey": palettes.Set1[9][8],
    }

# Draw circle that represents speed c from origin
circles_static = models.ColumnDataSource(dict(x=[0.0], y=[0.0], sizes=[1.0]))
color = color_name_to_colorcode["grey"]
speed_c_circle = models.Circle(x="x", y="y", radius="sizes", line_color=color,
                               #fill_color="transparent"
                               fill_color=None
                               )
p.add_glyph(circles_static, speed_c_circle)

# Create the vector arrows

arrows = []
color = color_name_to_colorcode["blue"]
v_nh = models.NormalHead(fill_color=color, fill_alpha=0.5,
                         line_color=color)
v_arrow = \
    models.Arrow(end=v_nh, line_color=color, x_start=0.0, y_start=0.0,
                 x_end=v[0], y_end=v[1])
arrows.append(v_arrow)

#color = palettes.Muted9[2]
color = color_name_to_colorcode["red"]
uprime_nh = models.NormalHead(fill_color=color, fill_alpha=0.5,
                              line_color=color)
uprime_arrow = \
    models.Arrow(end=uprime_nh, line_color=color, x_start=0.0, y_start=0.0,
                 x_end=uprime[0], y_end=uprime[1])
arrows.append(uprime_arrow)

#color = palettes.Muted9[3]
color = color_name_to_colorcode["green"]
v_plus_uprime_nh = models.NormalHead(fill_color=color, fill_alpha=0.5,
                                     line_color=color)
v_plus_uprime_arrow = \
    models.Arrow(end=v_plus_uprime_nh, line_color=color,
                 x_start=0.0, y_start=0.0,
                 x_end=v_plus_uprime[0], y_end=v_plus_uprime[1])
arrows.append(v_plus_uprime_arrow)

#color = palettes.Muted9[4]
color = color_name_to_colorcode["brown"]
v_oplus_uprime_nh = models.NormalHead(fill_color=color, fill_alpha=0.5,
                                     line_color=color)
v_oplus_uprime_arrow = \
    models.Arrow(end=v_oplus_uprime_nh, line_color=color,
                 x_start=0.0, y_start=0.0,
                 x_end=v_oplus_uprime[0], y_end=v_oplus_uprime[1])
arrows.append(v_oplus_uprime_arrow)

for a in arrows:
    p.add_layout(a)

# Draw the movable points.
p.scatter(
    "x", "y",
    source=movable_points,
    size=18,
    color="red",
)

# Label the arrows.
p.text(
    "x", "y",
    text="label",
    source=movable_labels,
    x_offset=12,
    y_offset=8,
    text_font_size="12pt",
)

# Display numerical results below the figure.
info = models.Div(width=650)

# Index of the movable point currently being dragged.
# None means that no point is being dragged.
dragging = None
debug_drag = False
drag_count = 0
drag_move_print_period = 20


def update_info():
    """Recalculate the figure's properties."""

    v_mag = rv3.magnitude(np.array([v_arrow.x_end, v_arrow.y_end, 0.0]))
    uprime_mag = rv3.magnitude(np.array([uprime_arrow.x_end, uprime_arrow.y_end, 0.0]))
    v_plus_uprime_mag = rv3.magnitude(np.array([v_plus_uprime_arrow.x_end, v_plus_uprime_arrow.y_end, 0.0]))
    v_oplus_uprime_mag = rv3.magnitude(np.array([v_oplus_uprime_arrow.x_end, v_oplus_uprime_arrow.y_end, 0.0]))
    
    info.text = (
        f"   v  (blue)  mag {v_mag:.6f} c  ({v_arrow.x_end:.6f}, {v_arrow.y_end:.6f})<br>"
        f"   u' (red)   mag {uprime_mag:.6f} c  ({uprime_arrow.x_end:.6f}, {uprime_arrow.y_end:.6f})<br>"
        f"v+u'  (green) mag {v_plus_uprime_mag:.6f} c  ({v_plus_uprime_arrow.x_end:.6f}, {v_plus_uprime_arrow.y_end:.6f})<br>"
        f"v++u' (brown) mag {v_oplus_uprime_mag:.6f} c  ({v_oplus_uprime_arrow.x_end:.6f}, {v_oplus_uprime_arrow.y_end:.6f})<br>"
        f"{notification_msg}"
    )


def constrain_position(x, y):
    # R is the maximum distance from the origin that the returned
    # point is allowed to be.
    R = 0.99999999999
    r = math.hypot(x, y)
    if r > R:
        x *= R / r
        y *= R / r
    return x, y

def update_label(idx, x, y):
    xs = list(movable_labels.data["x"])
    ys = list(movable_labels.data["y"])
    xs[idx] = x
    ys[idx] = y
    movable_labels.data = dict(
        x=xs,
        y=ys,
        label=["v", "u'", "v+u'", "v++u'"],
    )

def update_arrow_and_label(idx, x, y):
    arrows[idx].x_end = x
    arrows[idx].y_end = y
    update_label(idx, x, y)

def update_v_plus_uprime(x, y):
    v_plus_uprime_arrow.x_end = x
    v_plus_uprime_arrow.y_end = y
    # TODO: Use a name instead of magic constant 2
    update_label(2, x, y)

def update_v_oplus_uprime(x, y):
    v_oplus_uprime_arrow.x_end = x
    v_oplus_uprime_arrow.y_end = y
    # TODO: Use a name instead of magic constant 3
    update_label(3, x, y)

# Things to be kept consistent with each other as updates are made:

# + The arrows drawn
#   + Currently global variables with names ending in "_arrow".
# + The circles labeling the movable points
#   + Currently stored in ColumnDataSource named movable_points
# + The labels to show
#   + Currently in global ColumnDataSource named movable_labels

def update_figure(idx, x, y):
    """Recalculate everything from the movable point."""

    if debug_drag and drag_count % drag_move_print_period == 0:
        print(f"update_figure: drag_count={drag_count} idx={idx} x={x} y={y}",
              flush=True)
    xs = list(movable_points.data["x"])
    ys = list(movable_points.data["y"])

    x, y = constrain_position(x, y)

    # Move the selected point.
    xs[idx] = x
    ys[idx] = y
    update_arrow_and_label(idx, x, y)

    # Recalculate the other points that should change.
    update_v_plus_uprime(xs[0]+xs[1], ys[0]+ys[1])

    v = rv3.c * np.array([xs[0], ys[0], 0.0])
    uprime = rv3.c * np.array([xs[1], ys[1], 0.0])
    relsum = rv3.add(v, uprime) / rv3.c
    update_v_oplus_uprime(relsum[0], relsum[1])

    movable_points.data = dict(
        x=xs,
        y=ys,
        label=["v", "u'"],
    )

    update_info()


def find_closest_movable_point_index(x, y):
    xs = movable_points.data["x"]
    ys = movable_points.data["y"]

    numpoints = len(movable_points.data['x'])

    # Calculate the distance from the cursor to each of the movable
    # points.
    distances = [
        math.hypot(x - xs[i], y - ys[i])
        for i in range(numpoints)
    ]

    # Find the nearest such point.
    i = min(range(numpoints), key=lambda i: distances[i])
    if debug_drag:
        print(f"drag_start: i={i} distances[i]={distances[i]}", flush=True)

    # i is the index of the nearest point, regardless of whether it is
    # judged to be "close enough" or not.
    return i, distances[i]


def drag_start(event):
    """Determine which movable point is being dragged."""

    global dragging
    global drag_count

    i, distance = find_closest_movable_point_index(event.x, event.y)

    # Start dragging only if sufficiently close.
    close_enough = False
    if distance < 0.10:
        close_enough = True
        dragging = i
        drag_count = 0
    else:
        dragging = None

    if debug_drag:
        print(f"event.x={event.x} .y={event.y} i={i} distance={distance} close_enough={close_enough} dragging={dragging}", flush=True)
    global notification_msg
    notification_msg = ""
    update_info()


def maybe_failed_drag_attempt(event):
    """Detect a 'long' press, which if followed by a mouse move may be
    a failed attempt to drag."""
    i, distance = find_closest_movable_point_index(event.x, event.y)
    close_enough = False
    if distance < 0.10:
        close_enough = True
        dragging = i
        drag_count = 0
    else:
        dragging = None
    global notification_msg
    if close_enough:
        notification_msg = f"If you are trying to drag a point, you must start moving the mouse more quickly after clicking the button."
    else:
        notification_msg = f"If you are trying to drag a point, you were distance {distance:.2f} units away, but need to be at most 0.1."
    update_info()


def drag_move(event):
    """Called repeatedly while the mouse is dragged."""

    global drag_count

    drag_count += 1
    if debug_drag and drag_count % drag_move_print_period == 0:
        print(f"drag_move dragging={dragging} drag_count={drag_count} x={event.x} y={event.y}", flush=True)

    if dragging is not None:
        update_figure(dragging, event.x, event.y)


def drag_end(event):
    """Finish dragging."""

    global dragging

    if dragging is not None:
        update_figure(dragging, event.x, event.y)

    dragging = None


# Register the mouse event callbacks.
p.on_event(events.PanStart, drag_start)
p.on_event(events.Pan, drag_move)
p.on_event(events.PanEnd, drag_end)
p.on_event(events.Press, maybe_failed_drag_attempt)

# Optionally register to other events for debug/learning purposes
def debug_event(event):
    print(
        f"{event.event_name:12s} "
        f"x={event.x:.3f} "
        f"y={event.y:.3f} "
        f"sx={event.sx:.1f} "
        f"sy={event.sy:.1f}",
        flush=True
    )

debug_events = False
if debug_events:
    for event_type in (
            events.Tap,
            events.Press,
            events.PanStart,
            #events.Pan,
            events.PanEnd,
            #events.MouseMove
    ):
        p.on_event(event_type, debug_event)

# Generate the initial figure.
update_info()

# Add the figure to the web page.
plotting.curdoc().add_root(layouts.column(p, info))

def document_ready(event):
    elapsed = time.monotonic() - start_time
    print(f"Document ready after {elapsed:.3f} seconds",
          flush=True)

plotting.curdoc().on_event(events.DocumentReady, document_ready)
