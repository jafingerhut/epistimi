#! /usr/bin/env python3

# To use this, run this command from a terminal where the bokeh Python
# package has been installed.
#
# bokeh serve --show scen4a.py
#
# It should run until you terminate it, e.g. by typing Ctrl-C in the
# terminal.

# Eqn. (1): \vec{u} - \vec{v} = \vec{d}/T

# Eqn. (2): \vec{d} = \vec{d}'_{\parallel} / \gamma_v + \vec{d}'_{\perp}
# where parallel and perp are relative to \vec{d}

# Eqn. (3): T'' = T/\gamma_u

# For Scenario 4, where these values are given:
# T'' > 0, d' > 0, vector v with magnitude < c
# Find: \vec{u}
# Constraints: u < c, Eqns. (1), (2), (3)

# I have found that there should always be a unique solution for
# \vec{u} for any given values satisfying the constraints.  I suspect
# there might be some minimum value of T'' > 0 below which there is no
# solution, but that is not clear to me yet.

# This program lets you click and drag to specify values for:
# + \vec{d'} (with arbitrarily chosen maximum of 1 light-year),
# + \vec{v}, with 0 < v < c, and
# + T'' (by magnitude of a vector, with minimum 0 and maximum 1 sec,
#   with 1 sec maximum chosen fairly arbitrarily).

# then it calculates the vector \vec{u} and displays it.

import math
import numpy as np
import time

import bokeh.plotting as plotting
import bokeh.models as models
import bokeh.events as events
import bokeh.layouts as layouts
import bokeh.palettes as palettes

import relvel3 as rv3
import scen4

start_time = time.monotonic()

notification_msg = ""

# Initial given values, and their maximum allowed values
v_fracofc   = np.array([0.0, 0.5, 0.0])
v_fracofc_max = 0.99999999
dprime_ltsec = np.array([0.3, 0.0, 0.0])
dprime_ltsec_max = 1.0
Tpp_base    = np.array([0.0, 1.1, 0.0])
Tpp_sec     = np.array([0.5, 0.0, 0.0])
Tpp_sec_min = 0.000001
Tpp_sec_max = 1.0

# Initial calculated results
u_fracofc = scen4.calculate_u_from_other_quantities(dprime_ltsec, v_fracofc,
                                                    Tpp_sec[0])

all_labels = ["v", "d'", "T''", "u"]

movable_points = models.ColumnDataSource(data=dict(
    x=[v_fracofc[0], dprime_ltsec[0], Tpp_base[0] + Tpp_sec[0]],
    y=[v_fracofc[1], dprime_ltsec[1], Tpp_base[1] + Tpp_sec[1]],
))

movable_labels = models.ColumnDataSource(data=dict(
    x=[v_fracofc[0], dprime_ltsec[0], Tpp_base[0] + Tpp_sec[0], u_fracofc[0]],
    y=[v_fracofc[1], dprime_ltsec[1], Tpp_base[1] + Tpp_sec[1], u_fracofc[1]],
    label=all_labels,
))

# Use dicts below to convert between name and index values, so we can
# use names instead of magic index constants in the code.  Better
# human understanding.
idx_to_name = {}
for idx, name in enumerate(all_labels):
    idx_to_name[idx] = name

name_to_idx = {}
for k, v in idx_to_name.items():
    name_to_idx[v] = k

# Create the figure.
p = plotting.figure(
    width=650,
    height=650,
    x_range=(-1.2, 1.2),
    y_range=(-1.2, 1.2),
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
                               fill_color=None)
p.add_glyph(circles_static, speed_c_circle)

# Create the vector arrows

arrows = []
color = color_name_to_colorcode["blue"]
v_nh = models.NormalHead(fill_color=color, fill_alpha=0.5,
                         line_color=color)
v_arrow = \
    models.Arrow(end=v_nh, line_color=color, x_start=0.0, y_start=0.0,
                 x_end=v_fracofc[0], y_end=v_fracofc[1])
arrows.append(v_arrow)

color = color_name_to_colorcode["red"]
dprime_nh = models.NormalHead(fill_color=color, fill_alpha=0.5,
                              line_color=color)
dprime_arrow = \
    models.Arrow(end=dprime_nh, line_color=color, x_start=0.0, y_start=0.0,
                 x_end=dprime_ltsec[0], y_end=dprime_ltsec[1])
arrows.append(dprime_arrow)

color = color_name_to_colorcode["green"]
#Tpp_nh = models.NormalHead(fill_color=color, fill_alpha=0.5,
#                           line_color=color)
Tpp_arrow = \
    models.Arrow(#end=Tpp_nh,
                 line_color=color,
                 x_start=Tpp_base[0], y_start=Tpp_base[1],
                 x_end=Tpp_base[0] + Tpp_sec[0], y_end=Tpp_base[1] + Tpp_sec[1])
arrows.append(Tpp_arrow)

color = color_name_to_colorcode["brown"]
u_nh = models.NormalHead(fill_color=color, fill_alpha=0.5,
                         line_color=color)
u_arrow = \
    models.Arrow(end=u_nh, line_color=color,
                 x_start=0.0, y_start=0.0,
                 x_end=u_fracofc[0], y_end=u_fracofc[1])
arrows.append(u_arrow)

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


def vector_description_str(arrow, name, color_str):
    mag = rv3.magnitude(np.array([arrow.x_end, arrow.y_end, 0.0]))
    tmp = f"({color_str})"
    s = f"{name:<6} {tmp:<7} mag {mag:.6f} c  ({arrow.x_end:.6f}, {arrow.y_end:.6f})<br>"
    return s


def update_info():
    """Recalculate the figure's properties."""

    s = ""
    s += vector_description_str(v_arrow, "v", "blue")
    s += vector_description_str(dprime_arrow, "d'", "red")
    s += f"T''   (green) {Tpp_arrow.x_end} sec<br>"
    #s += vector_description_str(Tpp_arrow, "T''", "green")
    s += vector_description_str(u_arrow, "u", "brown")
    s += notification_msg
    info.text = s


def constrain_to_circle(center_x, center_y, max_distance, x, y):
    # R is the maximum distance from the origin that the returned
    # point is allowed to be.
    R = 0.99999999999
    delta_x = x - center_x
    delta_y = y - center_x
    r = math.hypot(delta_x, delta_y)
    if r > max_distance:
        delta_x *= max_distance / r
        delta_y *= max_distance / r
    return center_x + delta_x, center_y + delta_y


def constrain_to_line(start_x, start_y, end_x, end_y, min_val, max_val, x, y):
    d = np.array([end_x - start_x, end_y - start_y, 0.0])
    d_mag = rv3.magnitude(d)
    d_unit = d / d_mag
    delta = np.array([x - start_x, y - start_y, 0.0])
    delta_component_parallel_to_d = np.dot(delta, d_unit)
    max_allowed = max_val
    if d_mag < max_allowed:
        max_allowed = d_mag
    if delta_component_parallel_to_d < min_val:
        delta_component_parallel_to_d = min_val
    elif delta_component_parallel_to_d > max_allowed:
        delta_component_parallel_to_d = max_allowed
    on_d = (np.array([start_x, start_y, 0.0]) +
            (d_unit * delta_component_parallel_to_d))
    return on_d[0], on_d[1]


def constrain_position(idx, x, y):
    name = idx_to_name[idx]
    if name == "v":
        # v_fracofc constrained to be magnitude <= v_fracofc_max
        return constrain_to_circle(0.0, 0.0, v_fracofc_max, x, y)
    elif name == "d'":
        # dprime_ltsec constrained to be magnitude <= dprime_ltsec_max
        # TODO: Maybe make the center point somewhere other than (0.0,
        # 0.0), so it doesn't overlap with v and u?
        return constrain_to_circle(0.0, 0.0, dprime_ltsec_max, x, y)
    elif name == "T''":
        # Tpp_sec constrained to be magnitude <= Tpp_sec_max, and also
        # only horizontal and to the right.
        end_x = Tpp_base[0] + Tpp_sec_max
        return constrain_to_line(Tpp_base[0], Tpp_base[1], end_x, Tpp_base[1],
                                 Tpp_sec_min, Tpp_sec_max, x, y)
    else:
        # idx is unexpected value
        assert False


def update_label(idx, x, y):
    xs = list(movable_labels.data["x"])
    ys = list(movable_labels.data["y"])
    xs[idx] = x
    ys[idx] = y
    movable_labels.data = dict(
        x=xs,
        y=ys,
        label=all_labels,
    )


def update_arrow_and_label(idx, x, y):
    arrows[idx].x_end = x
    arrows[idx].y_end = y
    update_label(idx, x, y)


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

    x, y = constrain_position(idx, x, y)

    # Move the selected point.
    xs[idx] = x
    ys[idx] = y
    update_arrow_and_label(idx, x, y)

    # Recalculate the other points that should change.
    v_fracofc = np.array([v_arrow.x_end, v_arrow.y_end, 0.0])
    dprime_ltsec = np.array([dprime_arrow.x_end, dprime_arrow.y_end, 0.0])
    Tpp_sec = Tpp_arrow.x_end
    u_fracofc = scen4.calculate_u_from_other_quantities(dprime_ltsec, v_fracofc,
                                                        Tpp_sec)
    update_arrow_and_label(name_to_idx["u"], u_fracofc[0], u_fracofc[1])

    movable_points.data = dict(
        x=xs,
        y=ys,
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
