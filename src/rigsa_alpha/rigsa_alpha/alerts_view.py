"""Live people and alert acknowledgement, separate from saved event history."""

from python_qt_binding.QtCore import QEvent, QObject, Qt
from python_qt_binding.QtGui import QBrush, QColor
from python_qt_binding.QtWidgets import (QAbstractItemView, QApplication, QCheckBox, QHBoxLayout,
                                         QHeaderView, QLabel, QPushButton, QTableWidget,
                                         QTableWidgetItem, QVBoxLayout, QWidget)

from rigsa_alpha.radar_plot import STALE_S

MOTION = {'static': 'Held', 'moving': 'Moving'}
HANDLED = {'ack': 'Acknowledged', 'false_alarm': 'False alarm'}


class ClickAgainClears(QObject):
    """Clicking the row that is already selected clears the selection."""

    def __init__(self, table):
        super().__init__(table)
        self.table = table
        self.armed = False     # the press that began a click was on the selected row
        table.viewport().installEventFilter(self)

    def eventFilter(self, obj, event):  # noqa: N802 - Qt override
        kind = event.type()
        if kind == QEvent.MouseButtonPress and event.button() == Qt.LeftButton:
            row = self.table.indexAt(event.pos()).row()
            selected = self.table.selectionModel().selectedRows()
            self.armed = row >= 0 and bool(selected) and selected[0].row() == row
        elif kind == QEvent.MouseButtonRelease and event.button() == Qt.LeftButton:
            armed, self.armed = self.armed, False
            if armed and self.table.indexAt(event.pos()).row() >= 0:
                self.table.clearSelection()
        return False


class AlertsView(QWidget):
    def __init__(self, acknowledge, select=None):
        super().__init__()
        self.acknowledge = acknowledge
        self.select = select     # called with the event number (None: cleared) on a click
        self.tracks = ()
        self.track_stamp = self.tracks_received = None
        self.pending = {}
        self.heard = set()
        self.handled = {}
        self.events = ()

        layout = QVBoxLayout(self)
        self.status = QLabel('Waiting for live people tracks')
        layout.addWidget(self.status)
        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(['ID', 'Distance', 'Bearing', 'Last seen',
                                              'Motion', 'Alert'])
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.verticalHeader().hide()
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        ClickAgainClears(self.table)
        self.table.itemSelectionChanged.connect(self._selection_changed)
        layout.addWidget(self.table, 1)
        controls = QHBoxLayout()
        self.ack_button = QPushButton('Acknowledge selected')
        self.ack_all_button = QPushButton('Ack all')
        self.mute = QCheckBox('Mute alert sound')
        self.ack_button.clicked.connect(self._ack_selected)
        self.ack_all_button.clicked.connect(self._ack_all)
        controls.addWidget(self.ack_button)
        controls.addWidget(self.ack_all_button)
        controls.addStretch(1)
        controls.addWidget(self.mute)
        layout.addLayout(controls)
        self._buttons()

    def on_alert(self, alert, now):
        event = alert['event']
        self.pending[event] = alert, now
        if event not in self.heard:
            self.heard.add(event)
            if event not in self.handled and not self.mute.isChecked():
                QApplication.beep()
        self.refresh(now)

    def on_tracks(self, tracks, stamp, now):
        self.tracks, self.track_stamp, self.tracks_received = tracks, stamp, now
        for row in tracks:
            event = row['event']
            self.pending.pop(event, None)
            if row['state'] in HANDLED:
                self.handled[event] = row['state']

    def set_state(self, event, action):
        self.handled[event] = action

    def reset(self, now):
        self.tracks = ()
        self.track_stamp = self.tracks_received = None
        self.pending.clear()
        self.heard.clear()
        self.handled.clear()
        self.refresh(now)

    def refresh(self, now):
        track_age = None if self.tracks_received is None else now - self.tracks_received
        tracks = {row['event']: (row, track_age, self.track_stamp) for row in self.tracks
                  if track_age is not None and track_age < STALE_S}
        for event, (alert, received) in tuple(self.pending.items()):
            if now - received >= STALE_S:
                del self.pending[event]
            elif event not in tracks:
                tracks[event] = (alert, now - received, None)
        if tracks:
            self.status.setText(f'{len(tracks)} live {"person" if len(tracks) == 1 else "people"}')
        elif track_age is None:
            self.status.setText('Waiting for live people tracks')
        elif track_age >= STALE_S:
            self.status.setText('Track feed stale')
        else:
            self.status.setText('No confirmed people')
        selected = self._selected()
        self.events = tuple(sorted(tracks))
        self.table.blockSignals(True)
        try:
            self.table.clearSelection()
            self.table.setRowCount(len(self.events))
            for i, event in enumerate(self.events):
                row, age, stamp = tracks[event]
                action = self.handled.get(event)
                bearing = row.get('bearing_deg')
                distance = row.get('distance')
                last_seen = row.get('last_seen')
                if stamp is None:
                    seen = f'{age:.1f} s ago'  # newly detected alert, before its first track row
                else:
                    seen = '—' if last_seen is None else f'{max(0, stamp-last_seen)+age:.1f} s ago'
                readings = (str(row['track']), '—' if distance is None else f'{distance:.1f} m',
                            _bearing(bearing, row.get('direction')), seen,
                            MOTION.get(row.get('motion'), '—'), HANDLED.get(action, 'NEW'))
                for j, reading in enumerate(readings):
                    item = self.table.item(i, j)
                    if item is None:
                        item = QTableWidgetItem()
                        item.setTextAlignment(Qt.AlignCenter)
                        self.table.setItem(i, j, item)
                    item.setText(reading)
                    item.setBackground(QBrush() if action else QBrush(QColor('#ffe09a')))
                    item.setForeground(QBrush() if action else QBrush(QColor('#332000')))
                if event == selected:
                    self.table.selectRow(i)
        finally:
            self.table.blockSignals(False)
        self._buttons()

    def _selected(self):
        selection = self.table.selectionModel().selectedRows()
        if selection and selection[0].row() < len(self.events):
            return self.events[selection[0].row()]
        return None

    def clear_selection(self):
        self.table.blockSignals(True)
        try:
            self.table.clearSelection()
        finally:
            self.table.blockSignals(False)
        self._buttons()

    def _selection_changed(self):
        self._buttons()
        if self.select is not None:
            self.select(self._selected())

    def _buttons(self):
        selected = self._selected()
        self.ack_button.setEnabled(selected is not None and selected not in self.handled)
        self.ack_all_button.setEnabled(any(event not in self.handled for event in self.events))

    def _ack_selected(self):
        event = self._selected()
        if event is not None and event not in self.handled:
            self.acknowledge((event,))

    def _ack_all(self):
        self.acknowledge(tuple(event for event in self.events if event not in self.handled))


def _bearing(degrees, fallback):
    if degrees is None:
        return fallback or '—'
    if degrees == 0:
        return '0°'
    return f'{abs(degrees):.0f}° {"left" if degrees > 0 else "right"}'
