import html
import math

from PyQt5.QtCore import pyqtSignal, Qt
from PyQt5.QtGui import QColor
from PyQt5.QtWidgets import (QLabel, QDialog, QVBoxLayout,
                             QTextBrowser)
from qgis.core import (QgsGeometry, QgsPointXY, QgsRectangle, QgsWkbTypes,
                       QgsFeatureRequest, QgsSpatialIndex, QgsDistanceArea,
                       QgsProject, QgsVectorLayer)
from qgis.gui import (QgsMapTool, QgsMapToolEmitPoint, QgsMapToolIdentify,
                      QgsRubberBand, QgsVertexMarker)


class MeasureTool(QgsMapTool):
    """ Toolbar "Connect" (ported from nodesqc), two modes (setMode):

    'distance' -- left click adds a point; a dashed rubber line follows the
        cursor with the segment length and azimuth next to it; several
        clicks = polyline with the running total.
    'area' -- left click adds a polygon vertex; area and perimeter of the
        polygon (closed back to the first vertex) are shown live.

    Right click or double click finishes (the result stays drawn until the
    next click starts a new one); Esc clears; Backspace undoes the last
    point. Snap: within 12 px of a point of a visible point layer the
    cursor sticks to it (blue square) -- hold Ctrl to disable. The mouse
    wheel keeps zooming while measuring. Results also go to the status bar.
    """
    SNAP_PX = 12

    def __init__(self, canvas, owner=None):
        QgsMapTool.__init__(self, canvas)
        self.canvas = canvas
        self.owner = owner
        self.points = []
        self.finished = False
        self.mode = 'distance'
        self.band = QgsRubberBand(canvas, QgsWkbTypes.LineGeometry)
        self.band.setColor(QColor(230, 0, 0))
        self.band.setWidth(3)
        self.poly = QgsRubberBand(canvas, QgsWkbTypes.PolygonGeometry)
        self.poly.setColor(QColor(230, 0, 0, 200))
        self.poly.setFillColor(QColor(230, 0, 0, 45))
        self.poly.setWidth(2)
        self.temp = QgsRubberBand(canvas, QgsWkbTypes.LineGeometry)
        self.temp.setColor(QColor(230, 0, 0, 200))
        self.temp.setWidth(2)
        self.temp.setLineStyle(Qt.DashLine)
        self.markers = []
        self.snapMarker = QgsVertexMarker(canvas)
        self.snapMarker.setIconType(QgsVertexMarker.ICON_BOX)
        self.snapMarker.setColor(QColor(0, 90, 230))
        self.snapMarker.setIconSize(14)
        self.snapMarker.setPenWidth(2)
        self.snapMarker.hide()
        self.label = QLabel(canvas)
        self.label.setStyleSheet(
            "QLabel { background: rgba(255,255,255,235); color: #111;"
            " border: 1px solid #c00; border-radius: 3px; padding: 3px 6px;"
            " font-weight: bold; }")
        self.label.setAttribute(Qt.WA_TransparentForMouseEvents)
        self.label.hide()
        self.setCursor(Qt.CrossCursor)

    # ---------- geometry ----------
    def _geographic(self):
        crs = self.canvas.mapSettings().destinationCrs()
        if not crs.isGeographic():
            return None
        da = QgsDistanceArea()
        da.setSourceCrs(crs, QgsProject.instance().transformContext())
        da.setEllipsoid('WGS84')
        return da

    def _distance(self, p1, p2):
        da = self._geographic()
        if da is not None:
            return da.measureLine([p1, p2])
        return math.hypot(p2.x() - p1.x(), p2.y() - p1.y())

    @staticmethod
    def _azimuth(p1, p2):
        return math.degrees(math.atan2(p2.x() - p1.x(), p2.y() - p1.y())) % 360.0

    @staticmethod
    def _fmt(d):
        return ("%.1f m" % d) if d < 10000 else ("%.3f km" % (d / 1000.0))

    def _length(self, pts):
        return sum(self._distance(pts[i], pts[i + 1]) for i in range(len(pts) - 1))

    def _area(self, pts):
        """(area m2, perimeter m) of the polygon closed back to pts[0]."""
        ring = pts + pts[:1]
        if len(pts) < 3:
            return 0.0, self._length(ring)
        da = self._geographic()
        if da is not None:
            g = QgsGeometry.fromPolygonXY([ring])
            return da.measureArea(g), da.measurePerimeter(g)
        a2 = sum(ring[i].x() * ring[i + 1].y() - ring[i + 1].x() * ring[i].y()
                 for i in range(len(ring) - 1))
        return abs(a2) / 2.0, self._length(ring)

    @staticmethod
    def _fmtArea(a):
        if a >= 1.0e6:
            return "%.3f km\u00b2 (%.1f ha)" % (a / 1.0e6, a / 1.0e4)
        if a >= 1.0e4:
            return "%.2f ha (%.0f m\u00b2)" % (a / 1.0e4, a)
        return "%.1f m\u00b2" % a

    def _areaText(self, pts):
        a, per = self._area(pts)
        return "Area %s\nPerimetro %s  (%d vertices)" % (self._fmtArea(a), self._fmt(per), len(pts))

    def setMode(self, mode):
        self.reset()
        self.mode = 'area' if mode == 'area' else 'distance'

    # ---------- snap ----------
    def _snap(self, event):
        pt = self.toMapCoordinates(event.pos())
        if event.modifiers() & Qt.ControlModifier:
            self.snapMarker.hide()
            return pt
        tol = self.SNAP_PX * self.canvas.mapUnitsPerPixel()
        rect = QgsRectangle(pt.x() - tol, pt.y() - tol, pt.x() + tol, pt.y() + tol)
        dest = self.canvas.mapSettings().destinationCrs()
        best, bestd = None, None
        for lyr in self.canvas.layers():
            if (not isinstance(lyr, QgsVectorLayer)
                    or lyr.geometryType() != QgsWkbTypes.PointGeometry
                    or lyr.crs() != dest):
                continue
            req = QgsFeatureRequest().setFilterRect(rect).setNoAttributes().setLimit(200)
            for f in lyr.getFeatures(req):
                g = f.geometry()
                if g is None or g.isEmpty():
                    continue
                q = g.asMultiPoint()[0] if g.isMultipart() else g.asPoint()
                d = math.hypot(q.x() - pt.x(), q.y() - pt.y())
                if d <= tol and (bestd is None or d < bestd):
                    best, bestd = QgsPointXY(q), d
        if best is not None:
            self.snapMarker.setCenter(best)
            self.snapMarker.show()
            return best
        self.snapMarker.hide()
        return pt

    # ---------- drawing ----------
    def _showLabel(self, text, pos):
        self.label.setText(text)
        self.label.adjustSize()
        x, y = pos.x() + 16, pos.y() + 16
        if x + self.label.width() > self.canvas.width():
            x = pos.x() - self.label.width() - 10
        if y + self.label.height() > self.canvas.height():
            y = pos.y() - self.label.height() - 10
        self.label.move(max(0, x), max(0, y))
        self.label.show()
        self.label.raise_()

    def _status(self, msg):
        if self.owner is not None:
            self.owner.statusBar().showMessage(msg)

    def _redrawPoly(self, extra=None):
        self.poly.reset(QgsWkbTypes.PolygonGeometry)
        pts = self.points + ([extra] if extra is not None else [])
        for i, q in enumerate(pts):
            self.poly.addPoint(q, i == len(pts) - 1)

    def _addMarker(self, pt):
        m = QgsVertexMarker(self.canvas)
        m.setCenter(pt)
        m.setColor(QColor(230, 0, 0))
        m.setIconType(QgsVertexMarker.ICON_CIRCLE)
        m.setIconSize(10)
        m.setPenWidth(2)
        self.markers.append(m)

    def reset(self):
        self.points = []
        self.finished = False
        self.band.reset(QgsWkbTypes.LineGeometry)
        self.temp.reset(QgsWkbTypes.LineGeometry)
        self.poly.reset(QgsWkbTypes.PolygonGeometry)
        for m in self.markers:
            self.canvas.scene().removeItem(m)
        self.markers = []
        self.label.hide()
        self.snapMarker.hide()

    def _finish(self):
        self.temp.reset(QgsWkbTypes.LineGeometry)
        if self.mode == 'area':
            if len(self.points) < 3:
                self.reset()
                self._status("Area: sao precisos pelo menos 3 pontos")
                return
            self.finished = True
            self._redrawPoly()
            txt = self._areaText(self.points)
            self._status(txt.replace("\n", "  |  ") + "   -- clique para novo poligono, Esc apaga")
            cx = sum(q.x() for q in self.points) / len(self.points)
            cy = sum(q.y() for q in self.points) / len(self.points)
            self._showLabel(txt, self.toCanvasCoordinates(QgsPointXY(cx, cy)))
            return
        if len(self.points) < 2:
            self.reset()
            return
        self.finished = True
        p1, p2 = self.points[-2], self.points[-1]
        msg = "Ultimo trecho %s  Az %.1f\u00b0" % (self._fmt(self._distance(p1, p2)),
                                                 self._azimuth(p1, p2))
        if len(self.points) > 2:
            msg += "  |  Total %s (%d pontos)" % (self._fmt(self._length(self.points)),
                                                 len(self.points))
        self._status(msg + "   -- clique para nova medida, Esc apaga")
        self._showLabel(msg.replace("  |  ", "\n"), self.toCanvasCoordinates(p2))

    # ---------- events ----------
    def canvasReleaseEvent(self, event):
        if event.button() == Qt.RightButton:
            self._finish()
            return
        if event.button() != Qt.LeftButton:
            return
        pt = self._snap(event)
        if self.finished:
            self.reset()
        if self.points and self._distance(self.points[-1], pt) == 0:
            return
        self.points.append(pt)
        if self.mode == 'area':
            self._redrawPoly()
        else:
            self.band.addPoint(pt, True)
        self._addMarker(pt)
        if len(self.points) == 1:
            if self.mode == 'area':
                self._status("Area: clique os vertices do poligono (direito/duplo clique "
                             "fecha, Esc apaga, Backspace desfaz, Ctrl desliga o ima)")
            else:
                self._status("Medida: clique o proximo ponto (direito/duplo clique "
                             "termina, Esc apaga, Ctrl desliga o ima)")

    def canvasDoubleClickEvent(self, event):
        self._finish()

    def canvasMoveEvent(self, event):
        pt = self._snap(event)
        if not self.points or self.finished:
            return
        if self.mode == 'area':
            self._redrawPoly(pt)
            if len(self.points) >= 2:
                txt = self._areaText(self.points + [pt])
            else:
                txt = "%s  (mais 1 ponto para ter area)" % self._fmt(
                    self._distance(self.points[-1], pt))
        else:
            self.temp.reset(QgsWkbTypes.LineGeometry)
            self.temp.addPoint(self.points[-1], False)
            self.temp.addPoint(pt, True)
            p0 = self.points[-1]
            txt = "%s   Az %.1f\u00b0" % (self._fmt(self._distance(p0, pt)),
                                         self._azimuth(p0, pt))
            if len(self.points) > 1:
                txt += "\nTotal %s" % self._fmt(self._length(self.points + [pt]))
        self._showLabel(txt, event.pos())
        self._status(txt.replace("\n", "  |  "))

    def keyPressEvent(self, event):
        if event.key() == Qt.Key_Escape:
            self.reset()
            self._status("Medida apagada")
        elif event.key() == Qt.Key_Backspace and self.points and not self.finished:
            self.points.pop()
            if self.mode == 'area':
                self._redrawPoly()
            else:
                self.band.removeLastPoint()
            self.canvas.scene().removeItem(self.markers.pop())
            self.temp.reset(QgsWkbTypes.LineGeometry)
            if not self.points:
                self.label.hide()
        else:
            QgsMapTool.keyPressEvent(self, event)

    def deactivate(self):
        try:
            self.reset()
        except RuntimeError:
            pass        # canvas already destroyed (window closing)
        QgsMapTool.deactivate(self)


class ConnectTool(QgsMapToolEmitPoint):
    """ Map tool to connect points."""

    line_complete = pyqtSignal(QgsPointXY, QgsPointXY)

    def __init__(self, canvas):
        self.canvas = canvas
        QgsMapToolEmitPoint.__init__(self, canvas)
        self.start_point = None
        self.end_point = None
        self.rubberband = None

    def canvasMoveEvent(self, event):
        if self.start_point:
            point = self.toMapCoordinates(event.pos())
            if self.rubberband:
                self.rubberband.reset()
            else:
                self.rubberband = QgsRubberBand(self.canvas,
                                                QgsWkbTypes.LineGeometry)
                self.rubberband.setColor(QColor(Qt.blue))
            # set the geometry for the rubberband
            points = [self.start_point, point]
            self.rubberband.setToGeometry(QgsGeometry.fromPolylineXY(points),
                                          None)

    def canvasPressEvent(self, e):
        if self.start_point is None:
            self.start_point = self.toMapCoordinates(e.pos())
        else:
            self.end_point = self.toMapCoordinates(e.pos())
            # kill the rubberband
            if self.rubberband:
                self.rubberband.reset()
            # line is done, emit a signal
            self.line_complete.emit(self.start_point, self.end_point)
            # reset the points
            self.start_point = None
            self.end_point = None

    def deactivate(self):
        # switching to another tool mid-measurement: drop the half-drawn
        # line instead of leaving it on the canvas
        self.start_point = None
        self.end_point = None
        if self.rubberband:
            self.rubberband.reset(QgsWkbTypes.LineGeometry)
        QgsMapToolEmitPoint.deactivate(self)


class infoTool(QgsMapToolIdentify):
    """ Map tool to show every attribute (plus X/Y) of the point clicked,
    on whichever visible vector layer is on top (else the value of a
    raster there). Works for any layer -- it doesn't assume specific
    column names. The answer goes to a non-modal window that stays open
    and is updated at each click (no Enter needed between clicks); the
    point clicked is marked on the map while the tool is active. """

    def __init__(self, canvas):
        self.windows = canvas
        QgsMapToolIdentify.__init__(self, canvas)
        self.dlg = None
        self.text = None
        self.marker = None

    def _window(self):
        if self.dlg is None:
            self.dlg = QDialog(self.windows.window())
            self.dlg.setWindowFlags(self.dlg.windowFlags() | Qt.Tool)
            self.dlg.setAttribute(Qt.WA_ShowWithoutActivating)
            lay = QVBoxLayout(self.dlg)
            self.text = QTextBrowser()
            lay.addWidget(self.text)
            self.dlg.resize(380, 320)
        return self.dlg

    def _show(self, title, rows, pt):
        dlg = self._window()
        dlg.setWindowTitle("Info -- %s" % title)
        self.text.setHtml("<table cellspacing=2>%s</table>" % "".join(
            "<tr><td><b>%s</b></td><td>%s</td></tr>" % (html.escape(str(k)),
                                                        html.escape(str(v)))
            for k, v in rows))
        if not dlg.isVisible():
            dlg.show()
        if self.marker is None:
            self.marker = QgsVertexMarker(self.windows)
            self.marker.setColor(QColor('#ff0000'))
            self.marker.setIconType(QgsVertexMarker.ICON_CROSS)
            self.marker.setIconSize(16)
            self.marker.setPenWidth(2)
        self.marker.setCenter(pt)
        self.marker.show()

    def canvasReleaseEvent(self, event):
        found = self.identify(event.x(), event.y(),
                              self.TopDownStopAtFirst, self.VectorLayer)
        if not found:
            # no point/line under the cursor: value of a raster there
            # (e.g. the interpolated depth of the bathymetry raster)
            found = self.identify(event.x(), event.y(),
                                  self.TopDownStopAtFirst, self.RasterLayer)
            if not found:
                return
            pt = self.toMapCoordinates(event.pos())
            rows = list(found[0].mAttributes.items())
            rows.append(("X/Y", "%0.1f, %0.1f" % (pt.x(), pt.y())))
            self._show(found[0].mLayer.name(), rows, pt)
            return

        layer = found[0].mLayer
        feature = found[0].mFeature
        rows = [(field.name(), feature.attribute(field.name()))
                for field in feature.fields()]
        pt = self.toMapCoordinates(event.pos())
        geometry = feature.geometry()
        if geometry and not geometry.isEmpty():
            pt = geometry.centroid().asPoint()
            rows.append(("X/Y", "%0.1f, %0.1f" % (pt.x(), pt.y())))
        self._show(layer.name(), rows, pt)

    def deactivate(self):
        """ Leaving the Info tool: hide the marker (the window stays, with
        the last answer, until closed). """
        if self.marker is not None:
            try:
                self.windows.scene().removeItem(self.marker)
            except RuntimeError:          # canvas already gone (closing)
                pass
            self.marker = None
        QgsMapToolIdentify.deactivate(self)


class RectSelectTool(QgsMapToolEmitPoint):
    """ Map tool to select a rectangular area by click-and-drag. Emits
    area_selected(QgsRectangle, ctrl_held) with the map-coordinates
    extent when the mouse button is released -- ctrl_held is whether
    the Ctrl key was held at that moment (used by Edit's Select Rect to
    know whether to keep the tool active for chaining more selections;
    ignored by callers -- like countInArea -- that only take the
    rect). """

    area_selected = pyqtSignal(QgsRectangle, bool)

    def __init__(self, canvas):
        self.canvas = canvas
        QgsMapToolEmitPoint.__init__(self, canvas)
        self.start_point = None
        self.rubberband = None

    def canvasPressEvent(self, e):
        self.start_point = self.toMapCoordinates(e.pos())
        if self.rubberband:
            self.rubberband.reset(QgsWkbTypes.PolygonGeometry)
        else:
            self.rubberband = QgsRubberBand(self.canvas, QgsWkbTypes.PolygonGeometry)
            self.rubberband.setColor(QColor(255, 0, 0, 60))
            self.rubberband.setWidth(1)

    def canvasMoveEvent(self, e):
        if self.start_point is None or self.rubberband is None:
            return
        current = self.toMapCoordinates(e.pos())
        self._updateRubberband(self.start_point, current)

    def canvasReleaseEvent(self, e):
        if self.start_point is None:
            return
        end_point = self.toMapCoordinates(e.pos())
        rect = QgsRectangle(self.start_point, end_point)
        if self.rubberband:
            self.rubberband.reset(QgsWkbTypes.PolygonGeometry)
        self.start_point = None
        ctrl_held = bool(e.modifiers() & Qt.ControlModifier)
        self.area_selected.emit(rect, ctrl_held)

    def _updateRubberband(self, p1, p2):
        points = [
            QgsPointXY(p1.x(), p1.y()),
            QgsPointXY(p2.x(), p1.y()),
            QgsPointXY(p2.x(), p2.y()),
            QgsPointXY(p1.x(), p2.y()),
            QgsPointXY(p1.x(), p1.y()),
        ]
        self.rubberband.setToGeometry(QgsGeometry.fromPolygonXY([points]), None)


class CircleSelectTool(QgsMapToolEmitPoint):
    """ Map tool to select a circular area by click-and-drag: press at
    the center, drag out to set the radius, release. Emits
    circle_selected(center, radius, ctrl_held) with the center
    (QgsPointXY) and radius (map units, float) -- the caller filters
    points by plain distance-from-center, same idea as RectSelectTool's
    rect.contains() but circular. ctrl_held mirrors RectSelectTool/
    PointPickTool (used by Edit's Select to know whether to keep the
    tool active for chaining more selections). """

    circle_selected = pyqtSignal(QgsPointXY, float, bool)

    def __init__(self, canvas):
        self.canvas = canvas
        QgsMapToolEmitPoint.__init__(self, canvas)
        self.center = None
        self.rubberband = None

    def canvasPressEvent(self, e):
        self.center = self.toMapCoordinates(e.pos())
        if self.rubberband:
            self.rubberband.reset(QgsWkbTypes.PolygonGeometry)
        else:
            self.rubberband = QgsRubberBand(self.canvas, QgsWkbTypes.PolygonGeometry)
            self.rubberband.setColor(QColor(255, 0, 0, 60))
            self.rubberband.setWidth(1)

    def canvasMoveEvent(self, e):
        if self.center is None or self.rubberband is None:
            return
        current = self.toMapCoordinates(e.pos())
        radius = math.hypot(current.x() - self.center.x(), current.y() - self.center.y())
        self._updateRubberband(radius)

    def canvasReleaseEvent(self, e):
        if self.center is None:
            return
        current = self.toMapCoordinates(e.pos())
        radius = math.hypot(current.x() - self.center.x(), current.y() - self.center.y())
        if self.rubberband:
            self.rubberband.reset(QgsWkbTypes.PolygonGeometry)
        center = self.center
        self.center = None
        ctrl_held = bool(e.modifiers() & Qt.ControlModifier)
        self.circle_selected.emit(center, radius, ctrl_held)

    def _updateRubberband(self, radius):
        n = 48
        points = [
            QgsPointXY(self.center.x() + radius * math.cos(2 * math.pi * i / n),
                       self.center.y() + radius * math.sin(2 * math.pi * i / n))
            for i in range(n + 1)
        ]
        self.rubberband.setToGeometry(QgsGeometry.fromPolygonXY([points]), None)


class PointPickTool(QgsMapToolEmitPoint):
    """ Map tool to pick the single closest point feature to a click, on
    a given layer (set via setLayer() before use) -- used by Edit's
    "Select Point" mode to toggle points in/out of a running selection
    one at a time (the toggling itself happens in the slot connected to
    point_picked; this tool just reports which feature, if any, was
    close enough to the click).

    Picking is a nearest-feature search, with a pixel-tolerance cutoff
    -- converted to map units from the canvas's current scale -- so a
    click far from any point picks nothing instead of always grabbing
    the nearest one. The search itself is pre-filtered to the small
    bounding box around the click (+/- tol) using a QgsSpatialIndex
    (a real in-memory R-tree, built once per layer and cached -- see
    setLayer/_spatialIndex) instead of scanning every feature in the
    layer -- important on a big shots layer (tens of thousands of
    points), where a full per-click scan was the main reason
    single-point selection felt slow. A plain QgsFeatureRequest.
    setFilterRect() alone turned out to still cost roughly O(total
    features) in practice for this app's delimited-text layers, so the
    index is built and owned here rather than relied on from the
    provider. """

    # emits (picked feature's fid, or None; whether Ctrl was held) --
    # ctrl_held is used by Edit's Select Pt to know whether to keep the
    # tool active for picking more points in a row
    point_picked = pyqtSignal(object, bool)

    PICK_TOLERANCE_PX = 10

    def __init__(self, canvas):
        self.canvas = canvas
        QgsMapToolEmitPoint.__init__(self, canvas)
        self.layer = None
        self._index = None

    def setLayer(self, layer):
        # Rebuild the cached index only when the layer object actually
        # changes (Delete/Move/Undo/reload always hand in a brand-new
        # QgsVectorLayer even when the name is unchanged, and Edit's
        # Active Layer switch calls setLayer with a different layer) --
        # calling setLayer again with the SAME layer object (e.g. Edit's
        # Select re-picking Point mode without anything having changed)
        # keeps the existing index instead of rebuilding for nothing.
        if layer is not self.layer:
            self._index = None
        self.layer = layer

    def canvasReleaseEvent(self, e):
        ctrl_held = bool(e.modifiers() & Qt.ControlModifier)
        if self.layer is None or not self.layer.isValid():
            self.point_picked.emit(None, ctrl_held)
            return
        click_pt = self.toMapCoordinates(e.pos())
        tol = self.PICK_TOLERANCE_PX * self.canvas.mapUnitsPerPixel()

        if self._index is None:
            index = QgsSpatialIndex()
            for f in self.layer.getFeatures():
                geom = f.geometry()
                if geom and not geom.isEmpty():
                    index.insertFeature(f)
            self._index = index

        bbox = QgsRectangle(click_pt.x() - tol, click_pt.y() - tol,
                             click_pt.x() + tol, click_pt.y() + tol)
        candidate_ids = self._index.intersects(bbox)

        best_fid = None
        best_dist = None
        if not candidate_ids:
            self.point_picked.emit(None, ctrl_held)
            return
        request = QgsFeatureRequest().setFilterFids(candidate_ids)
        for feat in self.layer.getFeatures(request):
            geom = feat.geometry()
            if not geom or geom.isEmpty():
                continue
            pt = geom.asPoint()
            d = math.hypot(pt.x() - click_pt.x(), pt.y() - click_pt.y())
            if d <= tol and (best_dist is None or d < best_dist):
                best_dist = d
                best_fid = feat.id()
        self.point_picked.emit(best_fid, ctrl_held)


class MoveSelectionTool(QgsMapToolEmitPoint):
    """ Map tool to move a set of points by click-and-drag, used by
    Edit's "Move Selected" mode. The drag does NOT need to start
    exactly on one of the points -- press anywhere on the canvas, drag,
    release: the drag's map-coordinate delta (dx, dy) is what gets
    applied (by the caller, via move_complete) to every point that was
    given to setPoints() beforehand. A live rubber-band preview (the
    given points, offset by the drag so far) is shown while dragging,
    so the user sees the move before committing it on release. """

    move_complete = pyqtSignal(float, float)

    def __init__(self, canvas):
        self.canvas = canvas
        QgsMapToolEmitPoint.__init__(self, canvas)
        self.start_point = None
        self.points = []          # QgsPointXY, the selection's positions when the drag started
        self.rubberband = None

    def setPoints(self, points):
        self.points = points

    def canvasPressEvent(self, e):
        if not self.points:
            return
        self.start_point = self.toMapCoordinates(e.pos())
        if self.rubberband:
            self.rubberband.reset(QgsWkbTypes.PointGeometry)
        else:
            self.rubberband = QgsRubberBand(self.canvas, QgsWkbTypes.PointGeometry)
            self.rubberband.setColor(QColor(255, 140, 0))
            self.rubberband.setIconSize(12)

    def canvasMoveEvent(self, e):
        if self.start_point is None or not self.points:
            return
        current = self.toMapCoordinates(e.pos())
        dx = current.x() - self.start_point.x()
        dy = current.y() - self.start_point.y()
        self.rubberband.reset(QgsWkbTypes.PointGeometry)
        # Same batching as the Edit selection highlight (mapMenu.py's
        # _refreshEditSelectionHighlight): doUpdate=True on every point
        # forces a repaint per point, which -- called on every mouse-move
        # while dragging a big selection -- made the drag preview crawl.
        # Only the last point needs to trigger the repaint.
        n = len(self.points)
        for i, p in enumerate(self.points):
            self.rubberband.addPoint(QgsPointXY(p.x() + dx, p.y() + dy), i == n - 1)

    def canvasReleaseEvent(self, e):
        if self.start_point is None:
            return
        current = self.toMapCoordinates(e.pos())
        dx = current.x() - self.start_point.x()
        dy = current.y() - self.start_point.y()
        if self.rubberband:
            self.rubberband.reset(QgsWkbTypes.PointGeometry)
        self.start_point = None
        if abs(dx) > 1e-9 or abs(dy) > 1e-9:
            self.move_complete.emit(dx, dy)


class SelectTool(QgsMapToolEmitPoint):
    """ SEISPAS arrow tool. mode 'line': a click emits picked(point,
    button, modifiers); 'rect' / 'circle': a left drag draws the area and
    emits area(geometry, modifiers) on release (a drag shorter than a few
    pixels counts as a click). The right button always emits picked. """

    picked = pyqtSignal(QgsPointXY, int, int)
    area = pyqtSignal(QgsGeometry, int)

    def __init__(self, canvas):
        self.canvas = canvas
        QgsMapToolEmitPoint.__init__(self, canvas)
        self.mode = 'line'
        self.start = None
        self.start_px = None
        self.rubberband = None

    def _band(self):
        if self.rubberband is None:
            self.rubberband = QgsRubberBand(self.canvas, QgsWkbTypes.PolygonGeometry)
            self.rubberband.setColor(QColor(255, 200, 0, 70))
            self.rubberband.setStrokeColor(QColor(200, 120, 0))
            self.rubberband.setWidth(1)
        return self.rubberband

    def _geom(self, p):
        a = self.start
        if self.mode == 'rect':
            pts = [QgsPointXY(a.x(), a.y()), QgsPointXY(p.x(), a.y()),
                   QgsPointXY(p.x(), p.y()), QgsPointXY(a.x(), p.y()),
                   QgsPointXY(a.x(), a.y())]
        else:
            r = math.hypot(p.x() - a.x(), p.y() - a.y())
            n = 64
            pts = [QgsPointXY(a.x() + r * math.cos(2 * math.pi * i / n),
                              a.y() + r * math.sin(2 * math.pi * i / n))
                   for i in range(n + 1)]
        return QgsGeometry.fromPolygonXY([pts])

    def canvasPressEvent(self, e):
        if e.button() == Qt.LeftButton and self.mode in ('rect', 'circle'):
            self.start = self.toMapCoordinates(e.pos())
            self.start_px = e.pos()
            self._band().reset(QgsWkbTypes.PolygonGeometry)

    def canvasMoveEvent(self, e):
        if self.start is not None:
            self._band().setToGeometry(self._geom(self.toMapCoordinates(e.pos())), None)

    def canvasReleaseEvent(self, e):
        p = self.toMapCoordinates(e.pos())
        mods = int(e.modifiers())
        if self.start is not None and e.button() == Qt.LeftButton:
            self._band().reset(QgsWkbTypes.PolygonGeometry)
            moved = (e.pos() - self.start_px).manhattanLength() > 4
            g = self._geom(p) if moved else None
            self.start = None
            if g is not None:
                self.area.emit(g, mods)
                return
        self.picked.emit(p, int(e.button()), mods)

    def deactivate(self):
        if self.rubberband is not None:
            self.rubberband.reset(QgsWkbTypes.PolygonGeometry)
        self.start = None
        QgsMapToolEmitPoint.deactivate(self)
