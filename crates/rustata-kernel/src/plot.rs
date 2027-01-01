//! Structured graph data ([`PlotSpec`]) produced by the graphics commands.
//!
//! Every graphics command (`twoway`, `histogram`, `binscatter`, `coefplot`, ...) records one
//! [`PlotSpec`] on the session ([`StataSession::push_plot`](crate::StataSession::push_plot)):
//! exact plotted coordinates, bins, and confidence intervals plus titles, axes, legend, and
//! panel metadata. Front ends render it (the workbench UI as interactive SVG; `graph export` as a
//! standalone SVG string kept in [`PlotSpec::svg`]). The serialized form is the
//! `rustata-protocol` wire format (`tests/protocol_fixtures/plot_spec.json`), so every field
//! serializes explicitly and every coordinate must be finite.
//!
//! Colour and axis resolution are theme-neutral so one spec renders identically in the light
//! (export) and dark workbench themes:
//! - each layer carries a [`PlotLayer::palette_slot`], an index `0..SERIES_PALETTE_SLOTS` into
//!   the renderer's eight-colour series palette (never a hex value); each renderer resolves the
//!   slot against its own theme tokens;
//! - [`PlotSpec::x_axis`] / [`PlotSpec::y_axis`] carry the kernel-resolved data domain and tick
//!   values/labels ([`AxisSpec`]), so the headless SVG writer and the interactive UI never
//!   re-derive them.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

/// Number of series palette slots: a [`PlotLayer::palette_slot`] is in `0..SERIES_PALETTE_SLOTS`
/// (`SERIES_PALETTE[0..8]` of the visual spec; a ninth series reuses `slot mod 8`).
pub const SERIES_PALETTE_SLOTS: u8 = 8;

/// Graph family that produced a [`PlotSpec`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PlotKind {
    /// `twoway` (and its plottype shorthands `scatter`, `line`, ...).
    Twoway,
    /// `histogram`.
    Histogram,
    /// `binscatter`.
    Binscatter,
    /// `coefplot`.
    Coefplot,
    /// Any other `graph` family (`graph bar`, `graph box`, ...).
    Graph,
}

/// Orientation of a plot's value axis (coefficient plots and bar charts).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Orientation {
    #[default]
    Vertical,
    Horizontal,
}

/// Where the legend is drawn.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LegendPosition {
    #[default]
    Bottom,
    Top,
    Left,
    Right,
    Inside,
}

/// Legend metadata (`legend(...)`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LegendSpec {
    /// Draw the legend (`legend(off)` = `false`).
    pub show: bool,
    /// Entry labels in layer order (`legend(label(1 "...") ...)`); empty = layer labels.
    #[serde(default)]
    pub labels: Vec<String>,
    #[serde(default)]
    pub position: LegendPosition,
    /// `legend(rows(#))`.
    #[serde(default)]
    pub rows: Option<u32>,
    /// `legend(cols(#))`.
    #[serde(default)]
    pub cols: Option<u32>,
}

impl Default for LegendSpec {
    fn default() -> Self {
        Self {
            show: true,
            labels: Vec::new(),
            position: LegendPosition::Bottom,
            rows: None,
            cols: None,
        }
    }
}

/// A labelled axis tick (`xlabel(1 "low" 2 "high")`, coefficient names on a `coefplot` axis).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AxisTick {
    pub value: f64,
    pub label: String,
}

/// A kernel-resolved axis: the drawn data domain and its ticks with formatted labels.
///
/// The domain is tight (the data extent, widened only where the plot type requires it, such as
/// a bar or histogram baseline at zero); ticks are the values inside it with their display
/// strings, so every renderer places identical ticks and labels.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AxisSpec {
    /// `[low, high]` data domain (`low <= high`, both finite).
    pub domain: [f64; 2],
    /// Ticks in drawing order; every value lies inside [`Self::domain`].
    #[serde(default)]
    pub ticks: Vec<AxisTick>,
}

impl AxisSpec {
    /// Check that the domain is finite and ordered and every tick finite and inside it.
    fn validate(&self, axis: &str) -> Result<(), String> {
        let [low, high] = self.domain;
        if !low.is_finite() || !high.is_finite() {
            return Err(format!("{axis} axis domain is not finite"));
        }
        if low > high {
            return Err(format!("{axis} axis domain [{low}, {high}] is reversed"));
        }
        if let Some(tick) = self
            .ticks
            .iter()
            .find(|t| !t.value.is_finite() || t.value < low || t.value > high)
        {
            return Err(format!(
                "{axis} axis tick {} lies outside the domain [{low}, {high}]",
                tick.value
            ));
        }
        Ok(())
    }
}

/// One facet of a `by()` graph.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PlotPanel {
    /// Identifier referenced by [`PlotLayer`] `panel` fields.
    pub id: String,
    /// Facet title (`foreign = Domestic`).
    pub label: String,
    /// The `by()` variable values of this facet, in `by_groups` order.
    #[serde(default)]
    pub by_values: Vec<String>,
}

/// Optional presentation hints of a layer (`mcolor()`, `lpattern()`, ...).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct LayerStyle {
    #[serde(default)]
    pub color: Option<String>,
    #[serde(default)]
    pub marker: Option<String>,
    #[serde(default)]
    pub line_pattern: Option<String>,
    #[serde(default)]
    pub line_width: Option<f64>,
    #[serde(default)]
    pub fill_opacity: Option<f64>,
    /// The fill of markers, bars and areas that a do-file asks for: `#rrggbb`, `#rrggbbaa` or
    /// `none`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fill: Option<String>,
    /// The outline of markers, bars and areas that a do-file asks for.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub outline: Option<String>,
}

/// How histogram bar heights are scaled.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HistogramScale {
    #[default]
    Density,
    Fraction,
    Frequency,
    Percent,
}

/// One histogram bin `[start, end)` (the last bin is closed).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HistogramBin {
    pub start: f64,
    pub end: f64,
    /// Observations in the bin (frequency-weighted under `fweight`).
    pub count: u64,
    /// `count / (N * width)`.
    pub density: f64,
    /// `count / N`.
    pub fraction: f64,
}

/// One coefficient of a `coefplot` layer.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CoefEntry {
    /// Equation stripe (`None` for single-equation models).
    pub equation: Option<String>,
    /// Coefficient stripe (`x`, `1.foreign`, `_cons`).
    pub term: String,
    pub estimate: f64,
    /// Standard error; `None` when it is unavailable (no `e(V)`, or a missing, negative, or
    /// non-finite diagonal entry). A zero posted in `e(V)` stays `Some(0.0)`.
    pub se: Option<f64>,
    /// Lower confidence bound; `None` when no interval is drawn (no standard error, or
    /// `noci`), never a fabricated zero-width interval.
    pub ci_low: Option<f64>,
    /// Upper confidence bound (`None` exactly when [`Self::ci_low`] is `None`).
    pub ci_high: Option<f64>,
}

/// One plotted layer. Coordinates are `[x, y]` pairs (`[x, low, high]` for intervals); every
/// value is finite (observations with a missing coordinate are not plotted).
///
/// Every variant carries `palette_slot`: the series colour as an index
/// `0..SERIES_PALETTE_SLOTS` into the renderer's theme palette (`None` = the renderer assigns
/// one). Layers that inherit a colour (a paired `lfit`, an `rcap` after a point layer) carry the
/// slot they inherit, so renderers never re-derive pairing.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum PlotLayer {
    Scatter {
        label: Option<String>,
        points: Vec<(f64, f64)>,
        panel: Option<String>,
        #[serde(default)]
        style: LayerStyle,
        #[serde(default)]
        palette_slot: Option<u8>,
    },
    Line {
        label: Option<String>,
        points: Vec<(f64, f64)>,
        panel: Option<String>,
        #[serde(default)]
        style: LayerStyle,
        #[serde(default)]
        palette_slot: Option<u8>,
    },
    Connected {
        label: Option<String>,
        points: Vec<(f64, f64)>,
        panel: Option<String>,
        #[serde(default)]
        style: LayerStyle,
        #[serde(default)]
        palette_slot: Option<u8>,
    },
    Bar {
        label: Option<String>,
        /// `[x, height]` pairs.
        bars: Vec<(f64, f64)>,
        bar_width: Option<f64>,
        panel: Option<String>,
        #[serde(default)]
        style: LayerStyle,
        #[serde(default)]
        palette_slot: Option<u8>,
    },
    Rcap {
        label: Option<String>,
        /// `[x, low, high]` triples.
        intervals: Vec<(f64, f64, f64)>,
        panel: Option<String>,
        #[serde(default)]
        style: LayerStyle,
        #[serde(default)]
        palette_slot: Option<u8>,
    },
    /// `twoway rarea y1 y2 x` and the confidence band of `twoway lfitci`: the filled region
    /// between the `y1` and `y2` paths, as `[x, y1, y2]` triples in drawing order.
    Rarea {
        label: Option<String>,
        intervals: Vec<(f64, f64, f64)>,
        panel: Option<String>,
        #[serde(default)]
        style: LayerStyle,
        #[serde(default)]
        palette_slot: Option<u8>,
    },
    /// `twoway rline y1 y2 x` (and `lfitci, ciplot(rline)`): the `y1` and `y2` paths, as
    /// `[x, y1, y2]` triples in drawing order.
    Rline {
        label: Option<String>,
        intervals: Vec<(f64, f64, f64)>,
        panel: Option<String>,
        #[serde(default)]
        style: LayerStyle,
        #[serde(default)]
        palette_slot: Option<u8>,
    },
    Area {
        label: Option<String>,
        points: Vec<(f64, f64)>,
        baseline: f64,
        panel: Option<String>,
        #[serde(default)]
        style: LayerStyle,
        #[serde(default)]
        palette_slot: Option<u8>,
    },
    Lfit {
        label: Option<String>,
        /// The fitted line's endpoints (or evaluation grid).
        points: Vec<(f64, f64)>,
        slope: f64,
        intercept: f64,
        panel: Option<String>,
        #[serde(default)]
        style: LayerStyle,
        #[serde(default)]
        palette_slot: Option<u8>,
    },
    Histogram {
        label: Option<String>,
        bins: Vec<HistogramBin>,
        scale: HistogramScale,
        panel: Option<String>,
        #[serde(default)]
        style: LayerStyle,
        #[serde(default)]
        palette_slot: Option<u8>,
    },
    Binscatter {
        label: Option<String>,
        /// `[mean x, mean y]` per quantile bin.
        bins: Vec<(f64, f64)>,
        /// Fitted line (`linetype(lfit)`), absent for `linetype(none)`.
        fit_line: Option<Vec<(f64, f64)>>,
        n_quantiles: u32,
        controls: Vec<String>,
        absorb: Vec<String>,
        panel: Option<String>,
        #[serde(default)]
        style: LayerStyle,
        #[serde(default)]
        palette_slot: Option<u8>,
    },
    Coefplot {
        /// Model name (`.` for the active estimates).
        model: String,
        horizontal: bool,
        /// Confidence level of `ci_low`/`ci_high` (`95`).
        level: f64,
        entries: Vec<CoefEntry>,
        label: Option<String>,
        panel: Option<String>,
        #[serde(default)]
        style: LayerStyle,
        #[serde(default)]
        palette_slot: Option<u8>,
    },
}

impl PlotLayer {
    /// Wire name of the layer type (`scatter`, `line`, ...).
    #[must_use]
    pub const fn type_name(&self) -> &'static str {
        match self {
            Self::Scatter { .. } => "scatter",
            Self::Line { .. } => "line",
            Self::Connected { .. } => "connected",
            Self::Bar { .. } => "bar",
            Self::Rcap { .. } => "rcap",
            Self::Rarea { .. } => "rarea",
            Self::Rline { .. } => "rline",
            Self::Area { .. } => "area",
            Self::Lfit { .. } => "lfit",
            Self::Histogram { .. } => "histogram",
            Self::Binscatter { .. } => "binscatter",
            Self::Coefplot { .. } => "coefplot",
        }
    }

    /// The facet the layer is drawn in (`None` = the single panel).
    #[must_use]
    pub fn panel(&self) -> Option<&str> {
        match self {
            Self::Scatter { panel, .. }
            | Self::Line { panel, .. }
            | Self::Connected { panel, .. }
            | Self::Bar { panel, .. }
            | Self::Rcap { panel, .. }
            | Self::Rarea { panel, .. }
            | Self::Rline { panel, .. }
            | Self::Area { panel, .. }
            | Self::Lfit { panel, .. }
            | Self::Histogram { panel, .. }
            | Self::Binscatter { panel, .. }
            | Self::Coefplot { panel, .. } => panel.as_deref(),
        }
    }

    /// The series palette slot (`0..SERIES_PALETTE_SLOTS`), when resolved.
    #[must_use]
    pub const fn palette_slot(&self) -> Option<u8> {
        match self {
            Self::Scatter { palette_slot, .. }
            | Self::Line { palette_slot, .. }
            | Self::Connected { palette_slot, .. }
            | Self::Bar { palette_slot, .. }
            | Self::Rcap { palette_slot, .. }
            | Self::Rarea { palette_slot, .. }
            | Self::Rline { palette_slot, .. }
            | Self::Area { palette_slot, .. }
            | Self::Lfit { palette_slot, .. }
            | Self::Histogram { palette_slot, .. }
            | Self::Binscatter { palette_slot, .. }
            | Self::Coefplot { palette_slot, .. } => *palette_slot,
        }
    }

    /// Every numeric value the layer carries (coordinates, bins, intervals, fit parameters).
    fn numbers(&self) -> Vec<f64> {
        let pairs = |p: &[(f64, f64)]| p.iter().flat_map(|&(a, b)| [a, b]).collect::<Vec<_>>();
        match self {
            Self::Scatter { points, .. }
            | Self::Line { points, .. }
            | Self::Connected { points, .. } => pairs(points),
            Self::Bar {
                bars, bar_width, ..
            } => {
                let mut v = pairs(bars);
                v.extend(bar_width);
                v
            }
            Self::Rcap { intervals, .. }
            | Self::Rarea { intervals, .. }
            | Self::Rline { intervals, .. } => {
                intervals.iter().flat_map(|&(a, b, c)| [a, b, c]).collect()
            }
            Self::Area {
                points, baseline, ..
            } => {
                let mut v = pairs(points);
                v.push(*baseline);
                v
            }
            Self::Lfit {
                points,
                slope,
                intercept,
                ..
            } => {
                let mut v = pairs(points);
                v.extend([*slope, *intercept]);
                v
            }
            Self::Histogram { bins, .. } => bins
                .iter()
                .flat_map(|b| [b.start, b.end, b.density, b.fraction])
                .collect(),
            Self::Binscatter { bins, fit_line, .. } => {
                let mut v = pairs(bins);
                if let Some(fit) = fit_line {
                    v.extend(pairs(fit));
                }
                v
            }
            Self::Coefplot { level, entries, .. } => {
                let mut v = vec![*level];
                for e in entries {
                    v.push(e.estimate);
                    v.extend([e.se, e.ci_low, e.ci_high].into_iter().flatten());
                }
                v
            }
        }
    }
}

/// One graph produced by a graphics command.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PlotSpec {
    /// Session-unique identifier (`plot-1`, `plot-2`, ...; see
    /// [`StataSession::next_plot_id`](crate::StataSession::next_plot_id)).
    pub id: String,
    pub kind: PlotKind,
    /// Graph name (`name(...)`), `Graph` by default.
    #[serde(default)]
    pub name: Option<String>,
    /// The command that produced the graph (macro-expanded).
    #[serde(default)]
    pub command: Option<String>,
    pub title: Option<String>,
    pub subtitle: Option<String>,
    #[serde(default)]
    pub note: Option<String>,
    pub x_title: Option<String>,
    pub y_title: Option<String>,
    /// Reference lines `xline(...)`.
    pub x_lines: Vec<f64>,
    /// Reference lines `yline(...)`.
    pub y_lines: Vec<f64>,
    /// Labelled ticks (`xlabel(...)`); empty = automatic.
    #[serde(default)]
    pub x_ticks: Vec<AxisTick>,
    #[serde(default)]
    pub y_ticks: Vec<AxisTick>,
    /// Explicit axis ranges `[min, max]` (`xscale(range(...))`).
    #[serde(default)]
    pub x_range: Option<(f64, f64)>,
    #[serde(default)]
    pub y_range: Option<(f64, f64)>,
    #[serde(default)]
    pub x_log: bool,
    #[serde(default)]
    pub y_log: bool,
    /// Kernel-resolved x axis (domain, ticks, labels); `None` = the renderer resolves it.
    #[serde(default)]
    pub x_axis: Option<AxisSpec>,
    /// Kernel-resolved y axis (domain, ticks, labels); `None` = the renderer resolves it.
    #[serde(default)]
    pub y_axis: Option<AxisSpec>,
    pub legend: LegendSpec,
    /// `by()` variables (empty = no facets).
    pub by_groups: Vec<String>,
    /// Facets of a `by()` graph, in display order.
    pub panels: Vec<PlotPanel>,
    pub orientation: Orientation,
    pub layers: Vec<PlotLayer>,
    /// Deterministic standalone SVG rendering, when one has been produced.
    pub svg: Option<String>,
    /// Free-form extra data (observation counts, bin rules, ...).
    #[serde(default)]
    pub metadata: BTreeMap<String, serde_json::Value>,
}

impl PlotSpec {
    /// An empty graph of `kind` with identifier `id`.
    #[must_use]
    pub fn new(id: impl Into<String>, kind: PlotKind) -> Self {
        Self {
            id: id.into(),
            kind,
            name: None,
            command: None,
            title: None,
            subtitle: None,
            note: None,
            x_title: None,
            y_title: None,
            x_lines: Vec::new(),
            y_lines: Vec::new(),
            x_ticks: Vec::new(),
            y_ticks: Vec::new(),
            x_range: None,
            y_range: None,
            x_log: false,
            y_log: false,
            x_axis: None,
            y_axis: None,
            legend: LegendSpec::default(),
            by_groups: Vec::new(),
            panels: Vec::new(),
            orientation: Orientation::Vertical,
            layers: Vec::new(),
            svg: None,
            metadata: BTreeMap::new(),
        }
    }

    /// Check the wire invariants: every number finite, every layer `panel` declared in
    /// [`Self::panels`], every `palette_slot` below [`SERIES_PALETTE_SLOTS`], and every resolved
    /// axis domain ordered with its ticks inside it.
    pub fn validate(&self) -> Result<(), String> {
        for (axis, spec) in [("x", &self.x_axis), ("y", &self.y_axis)] {
            if let Some(spec) = spec {
                spec.validate(axis)
                    .map_err(|err| format!("plot {}: {err}", self.id))?;
            }
        }
        let axis_numbers = self
            .x_lines
            .iter()
            .chain(&self.y_lines)
            .chain(self.x_ticks.iter().map(|t| &t.value))
            .chain(self.y_ticks.iter().map(|t| &t.value))
            .chain(self.x_range.iter().flat_map(|(a, b)| [a, b]))
            .chain(self.y_range.iter().flat_map(|(a, b)| [a, b]));
        if let Some(bad) = axis_numbers.copied().find(|v| !v.is_finite()) {
            return Err(format!("plot {}: non-finite axis value {bad}", self.id));
        }
        for (i, layer) in self.layers.iter().enumerate() {
            if let Some(bad) = layer.numbers().into_iter().find(|v| !v.is_finite()) {
                return Err(format!(
                    "plot {}: layer {i} ({}) has a non-finite value {bad}",
                    self.id,
                    layer.type_name()
                ));
            }
            if let Some(slot) = layer.palette_slot()
                && slot >= SERIES_PALETTE_SLOTS
            {
                return Err(format!(
                    "plot {}: layer {i} ({}) palette_slot {slot} is not below {SERIES_PALETTE_SLOTS}",
                    self.id,
                    layer.type_name()
                ));
            }
            if let Some(panel) = layer.panel()
                && !self.panels.iter().any(|p| p.id == panel)
            {
                return Err(format!(
                    "plot {}: layer {i} references undeclared panel {panel}",
                    self.id
                ));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layers_serialize_with_a_type_tag_and_round_trip() {
        let mut spec = PlotSpec::new("plot-1", PlotKind::Twoway);
        spec.title = Some("Price vs weight".into());
        spec.layers.push(PlotLayer::Scatter {
            label: Some("price".into()),
            points: vec![(1.0, 2.0), (3.0, 4.5)],
            panel: None,
            style: LayerStyle::default(),
            palette_slot: None,
        });
        spec.layers.push(PlotLayer::Rcap {
            label: None,
            intervals: vec![(1.0, 0.5, 1.5)],
            panel: None,
            style: LayerStyle::default(),
            palette_slot: None,
        });
        let json = serde_json::to_value(&spec).unwrap();
        assert_eq!(json["kind"], "twoway");
        assert_eq!(json["layers"][0]["type"], "scatter");
        assert_eq!(
            json["layers"][0]["points"][1],
            serde_json::json!([3.0, 4.5])
        );
        assert_eq!(
            json["layers"][1]["intervals"][0],
            serde_json::json!([1.0, 0.5, 1.5])
        );
        assert_eq!(json["orientation"], "vertical");
        assert_eq!(json["legend"]["position"], "bottom");
        let back: PlotSpec = serde_json::from_value(json).unwrap();
        assert_eq!(back, spec);
        assert!(spec.validate().is_ok());
    }

    #[test]
    fn validate_rejects_non_finite_values_and_unknown_panels() {
        let mut spec = PlotSpec::new("p", PlotKind::Histogram);
        spec.layers.push(PlotLayer::Line {
            label: None,
            points: vec![(f64::NAN, 1.0)],
            panel: None,
            style: LayerStyle::default(),
            palette_slot: None,
        });
        assert!(spec.validate().unwrap_err().contains("non-finite"));
        spec.layers[0] = PlotLayer::Line {
            label: None,
            points: vec![(0.0, 1.0)],
            panel: Some("by-1".into()),
            style: LayerStyle::default(),
            palette_slot: None,
        };
        assert!(spec.validate().unwrap_err().contains("undeclared panel"));
        spec.panels.push(PlotPanel {
            id: "by-1".into(),
            label: "g = 1".into(),
            by_values: vec!["1".into()],
        });
        assert!(spec.validate().is_ok());
        spec.y_lines.push(f64::INFINITY);
        assert!(spec.validate().is_err());
    }

    #[test]
    fn palette_slots_and_resolved_axes_serialize_and_validate() {
        let mut spec = PlotSpec::new("plot-2", PlotKind::Twoway);
        spec.layers.push(PlotLayer::Scatter {
            label: None,
            points: vec![(1.0, 2.0)],
            panel: None,
            style: LayerStyle::default(),
            palette_slot: Some(0),
        });
        spec.layers.push(PlotLayer::Rcap {
            label: None,
            intervals: vec![(1.0, 1.5, 2.5)],
            panel: None,
            style: LayerStyle::default(),
            palette_slot: Some(SERIES_PALETTE_SLOTS - 1),
        });
        spec.x_axis = Some(AxisSpec {
            domain: [1.0, 1.0],
            ticks: vec![AxisTick {
                value: 1.0,
                label: "1".into(),
            }],
        });
        spec.y_axis = Some(AxisSpec {
            domain: [1.5, 2.5],
            ticks: vec![
                AxisTick {
                    value: 1.5,
                    label: "1.5".into(),
                },
                AxisTick {
                    value: 2.0,
                    label: "2".into(),
                },
            ],
        });
        assert!(spec.validate().is_ok());
        let json = serde_json::to_value(&spec).unwrap();
        assert_eq!(json["layers"][0]["palette_slot"], 0);
        assert_eq!(json["layers"][1]["palette_slot"], 7);
        assert_eq!(json["x_axis"]["domain"], serde_json::json!([1.0, 1.0]));
        assert_eq!(json["y_axis"]["ticks"][1]["label"], "2");
        let back: PlotSpec = serde_json::from_value(json).unwrap();
        assert_eq!(back, spec);
        assert_eq!(back.layers[1].palette_slot(), Some(7));

        // Older payloads without the fields still deserialize (unresolved slot and axes).
        let mut legacy = serde_json::to_value(PlotSpec::new("plot-3", PlotKind::Graph)).unwrap();
        legacy.as_object_mut().unwrap().remove("x_axis");
        legacy.as_object_mut().unwrap().remove("y_axis");
        let legacy: PlotSpec = serde_json::from_value(legacy).unwrap();
        assert_eq!((legacy.x_axis, legacy.y_axis), (None, None));
        let layer: PlotLayer = serde_json::from_value(serde_json::json!({
            "type": "line", "label": null, "points": [[0, 1]], "panel": null
        }))
        .unwrap();
        assert_eq!(layer.palette_slot(), None);

        let mut bad = spec.clone();
        if let PlotLayer::Scatter { palette_slot, .. } = &mut bad.layers[0] {
            *palette_slot = Some(SERIES_PALETTE_SLOTS);
        }
        assert!(bad.validate().unwrap_err().contains("palette_slot 8"));

        let mut bad = spec.clone();
        bad.x_axis = Some(AxisSpec {
            domain: [2.0, 1.0],
            ticks: Vec::new(),
        });
        assert!(bad.validate().unwrap_err().contains("reversed"));
        let mut bad = spec.clone();
        bad.y_axis.as_mut().unwrap().ticks[0].value = 3.0;
        assert!(bad.validate().unwrap_err().contains("outside the domain"));
        let mut bad = spec;
        bad.y_axis.as_mut().unwrap().domain[1] = f64::NAN;
        assert!(bad.validate().unwrap_err().contains("not finite"));
    }
}
