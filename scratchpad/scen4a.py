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

# For Scenario 4a, where these values are given:
# T'' > 0, d' > 0, vector v with magnitude < c
# Find: \vec{u}
# Constraints: u < c, Eqns. (1), (2), (3)

# I have found that there should always be a unique solution for
# \vec{u} for any given values satisfying the constraints.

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

# Data about all displayed values, including whether they are
# user-movable or not.

# Initial calculated value of u
init_v_fracofc = np.array([0.0, 0.5, 0.0])
init_dprime_ltsec = np.array([0.3, 0.0, 0.0])
init_Tpp_sec = np.array([0.5, 0.0, 0.0])
init_u_fracofc = scen4.calculate_u_from_other_quantities(
    init_dprime_ltsec,
    init_v_fracofc,
    init_Tpp_sec[0])

object_list = [
    {"label": "v",
     "units": "fracofc",
     "kind": "3dvector",
     "base": np.array([0.0, 0.0, 0.0]),
     "init": init_v_fracofc,
     "user_movable": True,
     "move_constraint": "within_circle",
     "max_magnitude": 0.99999999,
     "show_label": True,
     "color": "blue",
     },
    {"label": "d'",
     "units": "ltsec",
     "kind": "3dvector",
     "base": np.array([0.0, 0.0, 0.0]),
     "init": init_dprime_ltsec,
     "user_movable": True,
     "move_constraint": "within_circle",
     "max_magnitude": 1.0,
     "show_label": True,
     "color": "red",
     },
    {"label": "T''",
     "units": "sec",
     "kind": "1dvector",
     "base": np.array([0.0, 1.1, 0.0]),
     "init": init_Tpp_sec,
     "user_movable": True,
     "move_constraint": "on_horizontal_line",
     "min_magnitude": 0.000001,
     "max_magnitude": 1.0,
     "show_label": True,
     "color": "green",
     },
    {"label": "u",
     "units": "fracofc",
     "kind": "3dvector",
     "base": np.array([0.0, 0.0, 0.0]),
     "init": init_u_fracofc,
     "user_movable": True,
     "move_constraint": "within_circle",
     "max_magnitude": 0.99999999,
     "show_label": True,
     "color": "brown",
     },
    {"label": "d",
     "units": "ltsec",
     "kind": "3dvector",
     "base": np.array([0.0, 0.0, 0.0]),
     "init": np.array([0.0, 0.0, 0.0]),
     "user_movable": False,
     "show_label": True,
     "color": "brown",  # TODO
     },
    {"label": "T",
     "units": "sec",
     "kind": "1dvector",
     "base": np.array([0.0, 1.0, 0.0]),
     "init": np.array([0.0, 0.0, 0.0]),
     "user_movable": False,
     "show_label": True,
     "color": "brown",  # TODO
     },
    {"label": "T'",
     "units": "sec",
     "kind": "1dvector",
     "base": np.array([0.0, 1.05, 0.0]),
     "init": np.array([0.0, 0.0, 0.0]),
     "user_movable": False,
     "show_label": True,
     "color": "brown",  # TODO
     },
    {"label": "u'",
     "units": "fracofc",
     "kind": "3dvector",
     "base": np.array([0.0, 0.0, 0.0]),
     "init": np.array([0.0, 0.0, 0.0]),
     "user_movable": False,
     "show_label": True,
     "color": "brown",  # TODO
     },
    {"label": "d''",
     "units": "ltsec",
     "kind": "3dvector",
     "base": np.array([0.0, 0.0, 0.0]),
     "init": np.array([0.0, 0.0, 0.0]),
     "user_movable": False,
     "show_label": True,
     "color": "brown",  # TODO
     },
    ]

label_to_obj = {}
all_labels = []
for obj in object_list:
    label = obj["label"]
    all_labels.append(label)
    label_to_obj[label] = obj

movable_points_xs = []
movable_points_ys = []
movable_labels_xs = []
movable_labels_ys = []
for obj in object_list:
    if obj["user_movable"]:
        obj["movable_points_idx"] = len(movable_points_xs)
        movable_points_xs.append(obj["base"][0] + obj["init"][0])
        movable_points_ys.append(obj["base"][1] + obj["init"][1])
    if obj["show_label"]:
        obj["movable_labels_idx"] = len(movable_labels_xs)
        movable_labels_xs.append(obj["base"][0] + obj["init"][0])
        movable_labels_ys.append(obj["base"][1] + obj["init"][1])

movable_points = models.ColumnDataSource(data=dict(
    x=movable_points_xs,
    y=movable_points_ys,
))

movable_labels = models.ColumnDataSource(data=dict(
    x=movable_labels_xs,
    y=movable_labels_ys,
    label=all_labels,
))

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
for obj in object_list:
    color = color_name_to_colorcode[obj["color"]]
    nh = models.NormalHead(fill_color=color, fill_alpha=0.5,
                           line_color=color)
    start = obj["base"]
    delta = obj["init"]
    end = start + delta
    arrow = models.Arrow(end=nh, line_color=color,
                         x_start=start[0], y_start=start[1],
                         x_end=end[0], y_end=end[1])
    obj["arrow"] = arrow
    p.add_layout(arrow)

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


def unit_desc_str(obj):
    unit_str = obj["units"]
    if unit_str == "fracofc":
        unit_str = "c"
    return unit_str


def vector_3d_description_str(obj):
    label = obj["label"]
    arrow = obj["arrow"]
    color_str = obj["color"]
    vec = np.array([arrow.x_end - arrow.x_start, arrow.y_end - arrow.y_start,
                    0.0])
    mag = rv3.magnitude(vec)
    color_str = f"({color_str})"
    unit_str = unit_desc_str(obj)
    s = f"{label:<6} {color_str:<7} mag {mag:.6f} {unit_str}  ({arrow.x_end:.6f}, {arrow.y_end:.6f})<br>"
    return s


def vector_1d_description_str(obj):
    label = obj["label"]
    arrow = obj["arrow"]
    color_str = obj["color"]
    vec = np.array([arrow.x_end - arrow.x_start, arrow.y_end - arrow.y_start,
                    0.0])
    mag = rv3.magnitude(vec)
    color_str = f"({color_str})"
    unit_str = unit_desc_str(obj)
    s = f"{label:<6} {color_str:<7} {mag:.6f} {unit_str}<br>"
    return s


def object_description_str(obj):
    a = obj["arrow"]
    if obj["kind"] == "3dvector":
        return vector_3d_description_str(obj)
    elif obj["kind"] == "1dvector":
        return vector_1d_description_str(obj)


def update_info():
    """Recalculate the figure's properties."""

    s = ""
    for label in ["v", "u", "u'", "d", "T", "d'", "T'", "d''", "T''"]:
        obj = label_to_obj[label]
        a = obj["arrow"]
        if label.startswith("T"):
            s += f"{label:<6} ({obj['color']}) {a.x_end:.6f} {obj['units']}<br>"
            #s += vector_description_str(Tpp_arrow, "T''", "green")
        else:
            s += object_description_str(obj)
    s += notification_msg
    info.text = s


def constrain_to_circle(center_x, center_y, max_distance, x, y):
    # max_distance is the maximum distance from the origin that the
    # returned point is allowed to be.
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


def constrain_position(label, x, y):
    obj = label_to_obj[label]
    move_constraint = obj["move_constraint"]
    if move_constraint == "within_circle":
        return constrain_to_circle(obj["base"][0], obj["base"][1],
                                   obj["max_magnitude"], x, y)
    elif move_constraint == "on_horizontal_line":
        end_x = obj["base"][0] + obj["max_magnitude"]
        return constrain_to_line(obj["base"][0], obj["base"][1],
                                 end_x, obj["base"][1],
                                 obj["min_magnitude"], obj["max_magnitude"],
                                 x, y)
    else:
        # move_constraint is unexpected value
        assert False


def update_properties(label, x, y):
    obj = label_to_obj[label]
    arrow = obj["arrow"]
    arrow.x_end = x
    arrow.y_end = y
    if obj["user_movable"]:
        idx = obj["movable_points_idx"]
        xs = list(movable_points.data["x"])
        ys = list(movable_points.data["y"])
        xs[idx] = x
        ys[idx] = y
        movable_points.data = dict(
            x=xs,
            y=ys,
        )
    if obj["show_label"]:
        idx = obj["movable_labels_idx"]
        xs = list(movable_labels.data["x"])
        ys = list(movable_labels.data["y"])
        xs[idx] = x
        ys[idx] = y
        movable_labels.data = dict(
            x=xs,
            y=ys,
            label=all_labels,
        )


def update_derived_measurements(dprime_ltsec, u_fracofc, v_fracofc, Tpp_sec):
    data = scen4.calculate_other_measurements_from_core_measurements(
        dprime_ltsec, u_fracofc, v_fracofc, Tpp_sec)
    for lab in data.keys():
        obj = label_to_obj[lab]
        if obj["kind"] == "3dvector":
            assert type(data[lab]) is np.ndarray
            assert len(data[lab]) == 3
            x = data[lab][0]
            y = data[lab][1]
        elif obj["kind"] == "1dvector":
            #print(f"lab={lab} type(data[{lab}])={type(data[lab])}", flush=True)
            assert (type(data[lab]) is float) or (type(data[lab]) is np.float64)
            x = data[lab]
            y = obj["base"][1]
        else:
            assert False
        update_properties(lab, x, y)


# Initial calculated results
u_fracofc = scen4.calculate_u_from_other_quantities(
    label_to_obj["d'"]["init"],
    label_to_obj["v"]["init"],
    label_to_obj["T''"]["init"][0])
label_to_obj["u"]["init"] = u_fracofc
update_derived_measurements(label_to_obj["d'"]["init"],
                            u_fracofc,
                            label_to_obj["v"]["init"],
                            label_to_obj["T''"]["init"][0])


# Things to be kept consistent with each other as updates are made:

# + The arrows drawn
#   + Currently global variables with names ending in "_arrow".
# + The circles labeling the movable points
#   + Currently stored in ColumnDataSource named movable_points
# + The labels to show
#   + Currently in global ColumnDataSource named movable_labels

def update_figure(label, x, y):
    """Recalculate everything from the movable point."""

    if debug_drag and drag_count % drag_move_print_period == 0:
        print(f"update_figure: drag_count={drag_count} label={label} x={x} y={y}",
              flush=True)

    x, y = constrain_position(label, x, y)
    update_properties(label, x, y)

    # If u is moved, recalculate v.  In all other cases, choose to
    # recalculate u.
    # TODO: It might be nice to add some kind of way for user to
    # control whether moving T'' or d' updates only u, or only v.
    # Right now it is hard-coded to always move u.
    if label == "u":
        recalc_list = ["v"]
    else:
        recalc_list = ["u"]
    a = label_to_obj["d'"]["arrow"]
    dprime_ltsec = np.array([a.x_end, a.y_end, 0.0])
    a = label_to_obj["u"]["arrow"]
    u_fracofc = np.array([a.x_end, a.y_end, 0.0])
    a = label_to_obj["v"]["arrow"]
    v_fracofc = np.array([a.x_end, a.y_end, 0.0])
    Tpp_sec = label_to_obj["T''"]["arrow"].x_end
    for lab in recalc_list:
        if lab == "u":
            u_fracofc = scen4.calculate_u_from_other_quantities(dprime_ltsec,
                                                                v_fracofc,
                                                                Tpp_sec)
            update_properties("u", u_fracofc[0], u_fracofc[1])
        elif lab == "v":
            v_fracofc = scen4.calculate_v_from_other_quantities(dprime_ltsec,
                                                                u_fracofc,
                                                                Tpp_sec)
            update_properties("v", v_fracofc[0], v_fracofc[1])
    update_derived_measurements(dprime_ltsec, u_fracofc, v_fracofc, Tpp_sec)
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
        dragging = object_list[i]["label"]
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
