"""COBRApy FBA as process-bigraph components: ``DynamicFBAProcess`` and ``FBAStep``.

``DynamicFBAProcess`` is temporal: each interval it turns the current substrate
concentrations into Michaelis-Menten uptake rates, solves the FBA LP and returns
substrate and biomass deltas over that interval. ``FBAStep`` is non-temporal: it
consumes uptake rates from an upstream Process and reads the ``interval`` from
its inputs. Both compute one step with ``fba_deltas``.

Coupling (the dynamic-FBA contract):

    uptake u_a (mmol/gDW/hr, >= 0)  -> capped at pool_a / (biomass * dt)
                                    -> exchange lower_bound = -u_a
    realized flux v_a               -> delta_substrate = v_a * biomass * dt
    growth rate mu                  -> delta_biomass    = mu  * biomass * dt

The cap (spatio-flux's uptake budget) keeps the solve from consuming more than a
pool holds, so growth matches the substrate actually taken up; a pool at or below
zero supplies nothing. Each consumer is capped by the whole pool, so two
consumers of one pool can still overdraw it between them: keeping a shared pool
non-negative needs a store type that clamps on apply. A step whose uptakes are
too small to meet the model's fixed demands (e.g. ATPM) is starved: it returns
zero deltas instead of raising (see ``FBAStep``).

Extracted from CRM_FBA (``crm_dfba/processes/fba.py``); the module-level helpers
are framework-agnostic and usable without process-bigraph.
"""
from __future__ import annotations

import logging
import os
import warnings
from pathlib import Path
from typing import Dict, Mapping

import cobra
from cobra.io import load_model
from process_bigraph import Process, Step

from viva_cobra.processes.michaelis_menten import kinetic_table, mm_uptake_rates

try:  # contract metadata is optional — never break import if unavailable
    from bigraph_schema.contract import ProcessContract
except Exception:  # pragma: no cover - defensive
    ProcessContract = None

warnings.filterwarnings("ignore", category=UserWarning, module="cobra.util.solver")
warnings.filterwarnings("ignore", category=FutureWarning, module="cobra.medium.boundary_types")

logger = logging.getLogger(__name__)

# Bundled SBML GEMs live next to viva_cobra/models/.
_MODELS_DIR = Path(__file__).resolve().parent.parent / "models"


def _load_fba_model(model_file: str, bounds: dict):
    """Load a COBRApy model by SBML filename, absolute path, or cobrapy name.

    Resolution order for an ``.xml``/``.sbml`` name: ``$VIVA_COBRA_MODELS_DIR``,
    then the bundled ``viva_cobra/models/`` dir, then the literal path. A
    non-SBML name (e.g. ``"textbook"``) is loaded via ``cobra.io.load_model``.
    """
    search_dirs = [_MODELS_DIR]
    env_dir = os.environ.get("VIVA_COBRA_MODELS_DIR")
    if env_dir:
        search_dirs.insert(0, Path(env_dir))

    if model_file.endswith(".xml") or model_file.endswith(".sbml"):
        for d in search_dirs:
            p = (d / model_file).resolve()
            if p.exists():
                return _apply_bounds(cobra.io.read_sbml_model(str(p)), bounds)
        p = Path(model_file)
        if p.exists():
            return _apply_bounds(cobra.io.read_sbml_model(str(p)), bounds)
        raise FileNotFoundError(f"SBML file not found: {model_file}")

    return _apply_bounds(load_model(model_file), bounds)


def _apply_bounds(model, bounds):
    """Apply a ``{reaction_id: {lower, upper}}`` map of static bound overrides."""
    for rxn_id, limits in (bounds or {}).items():
        rxn = model.reactions.get_by_id(rxn_id)
        lower = limits.get("lower")
        upper = limits.get("upper")
        if lower is not None:
            rxn.lower_bound = float(lower)
        if upper is not None:
            rxn.upper_bound = float(upper)
    return model


def apply_uptake_bounds(model, uptakes: Mapping[str, float], substrate_rxns: Mapping[str, str]) -> None:
    """Set exchange lower bounds from uptake rates: ``lower_bound = -uptake``."""
    for resource, rxn_id in substrate_rxns.items():
        u = max(0.0, float(uptakes.get(resource, 0.0)))
        rxn = model.reactions.get_by_id(rxn_id)
        lb = -u
        if rxn.upper_bound < lb:
            rxn.upper_bound = lb
        rxn.lower_bound = lb


def _objective_model(config):
    """The configured model with its static bounds and, when given, the ``biomass_reaction`` objective."""
    model = _load_fba_model(model_file=config["model_file"], bounds=config.get("bounds", {}) or {})
    if config.get("biomass_reaction"):
        model.objective = config["biomass_reaction"]
    return model


def _feasible_with_open_supply(model, substrate_rxns: Dict[str, str]) -> bool:
    """Whether the LP is feasible with every tracked exchange opened to COBRApy's default bound, i.e. whether
    its infeasibility comes from the substrate supply alone. The bound changes are reverted on exit."""
    open_uptake = -float(cobra.Configuration().lower_bound)
    with model:
        apply_uptake_bounds(model, {r: open_uptake for r in substrate_rxns}, substrate_rxns)
        return model.optimize().status == "optimal"


def supply_limited_uptakes(
    uptakes: Mapping[str, float],
    substrates: Mapping[str, float],
    substrate_rxns: Mapping[str, str],
    biomass_time: float,
) -> Dict[str, float]:
    """Each tracked uptake (>= 0), capped at what its pool can supply over the step: pool / (biomass·Δt), given
    ``biomass_time`` = biomass·Δt. A pool at or below zero supplies nothing. With no biomass or no time, nothing is
    consumed, so the uptakes are left uncapped."""
    capped: Dict[str, float] = {}
    for resource in substrate_rxns:
        uptake = max(0.0, float(uptakes.get(resource, 0.0)))
        if biomass_time > 0.0:
            uptake = min(uptake, max(0.0, float(substrates.get(resource, 0.0))) / biomass_time)
        capped[resource] = uptake
    return capped


def fba_deltas(
    model,
    substrate_rxns: Dict[str, str],
    uptakes: Mapping[str, float],
    substrates: Mapping[str, float],
    biomass: float,
    interval: float,
) -> dict:
    """One dynamic-FBA step: cap each uptake at what its pool can supply over the step, pool / (biomass·Δt), set
    the exchange bounds, solve, and integrate the growth rate and exchange fluxes over ``interval`` into
    ``{"substrates": {...}, "biomass": float}`` deltas. A pool at or below zero supplies nothing, and no delta draws a
    pool below zero. A supply-limited (starved) LP gives zero deltas; any other non-optimal LP raises RuntimeError (see
    ``FBAStep``)."""
    uptakes = supply_limited_uptakes(uptakes, substrates, substrate_rxns, biomass * interval)
    apply_uptake_bounds(model, uptakes, substrate_rxns)
    solution = model.optimize()

    delta_subs = {r: 0.0 for r in substrate_rxns}
    delta_biomass = 0.0

    if solution.status != "optimal":
        if solution.status == "infeasible" and _feasible_with_open_supply(model, substrate_rxns):
            logger.debug("FBA starved: uptakes %s cannot meet the model's fixed demands; zero deltas", uptakes)
            return {"substrates": delta_subs, "biomass": delta_biomass}
        # Any other non-optimal LP is a defect in the model or its bounds. Returning zero deltas would look like
        # a step that ran and grew nothing, so fail loudly instead.
        raise RuntimeError(f"FBA solve not optimal: status {solution.status!r}")

    if interval > 0.0:
        mu = float(solution.objective_value)
        delta_biomass = mu * biomass * interval

        for resource, rxn_id in substrate_rxns.items():
            flux = float(solution.fluxes[rxn_id]) * biomass * interval
            available = max(0.0, float(substrates.get(resource, 0.0)))
            delta_subs[resource] = max(flux, -available)  # the cap makes this hold; this guards rounding

    return {
        "substrates": delta_subs,
        "biomass": delta_biomass,
    }


class FBAStep(Step):
    """Steady-state flux-balance analysis as a non-temporal Step.

    Solves the FBA linear program — maximize the biomass objective subject to
    the steady-state mass-balance S·v = 0 and flux bounds lb ≤ v ≤ ub — with
    exchange lower bounds set from the incoming uptake rates, each capped at
    what its pool can supply over the step, then converts the optimal growth
    rate and exchange fluxes into biomass and substrate deltas over the interval
    Δt supplied by the upstream temporal Process:

        uₐ ← min(max(0, uₐ), max(0, poolₐ) / (biomass · Δt))   (when biomass · Δt > 0)
        max  cᵀv   s.t.   S·v = 0,   lb ≤ v ≤ ub      (lb_exch,a = -uₐ)
        Δbiomass    = μ · biomass · Δt
        Δsubstrateₐ = max(vₐ · biomass · Δt, -max(0, poolₐ))   (no uptake draws a pool below 0)

    Starvation: when the substrates run out, as at the end of a batch culture,
    the uptakes fall below what the model's fixed demands (e.g. the ATPM lower
    bound) need, and the LP is infeasible. If the same LP is feasible with
    every tracked exchange opened to COBRApy's default bound
    (``cobra.Configuration().lower_bound``), the infeasibility is the substrate
    supply alone: the step is starved and returns zero deltas, no growth and no
    consumption, logged at debug level. An LP that stays infeasible with the
    supply open contradicts itself, and that, like any other non-optimal status
    (unbounded, ...), raises RuntimeError. A fixed demand set higher than the
    upstream kinetics can ever supply (e.g. ATPM above what Vmax allows) is the
    same LP fact as starvation, so it too shows as a run that never grows.

    config:
        model_file: SBML filename / path / cobrapy name (e.g. "textbook").
        substrate_update_reactions: {resource_name: exchange_reaction_id}.
        bounds: {reaction_id: {lower, upper}} static overrides (e.g. O2, ATPM).
        biomass_reaction: objective reaction id (defaults to the model's own).
    """

    description = (
        "Steady-state flux-balance analysis (FBA) LP: maximize the biomass "
        "objective cᵀv subject to the mass-balance constraint S·v = 0 and flux "
        "bounds lb ≤ v ≤ ub, with exchange lower bounds driven by the incoming "
        "uptake rates (lb = -u), each capped at what its pool can supply over the step. "
        "The optimal growth rate μ and exchange fluxes "
        "are integrated over the interval Δt into biomass and substrate deltas.\n"
        "   uₐ ← min(uₐ, poolₐ/(biomass·Δt));  max cᵀv  s.t.  S·v = 0,  lb ≤ v ≤ ub,  lb_exch,a = -uₐ\n"
        "   Δbiomass = μ·biomass·Δt;   Δsubstrateₐ = vₐ·biomass·Δt."
    )

    if ProcessContract is not None:
        contract = ProcessContract(
            summary=(
                "Steady-state FBA linear program (max cᵀv s.t. S·v = 0, "
                "lb ≤ v ≤ ub) with uptake-driven exchange bounds, returning "
                "biomass and substrate deltas over the step interval."
            ),
            symbols={
                "v": "vector of reaction fluxes (mmol / gDW / hr); the LP decision variables",
                "S": "stoichiometric matrix Sᵢⱼ (metabolite i × reaction j)",
                "c": "objective coefficient vector selecting the biomass reaction",
                "cᵀv": "objective value = growth rate μ of the biomass reaction",
                "μ": "optimal growth rate = solution.objective_value (1/hr)",
                "lb": "per-reaction lower flux bounds (uptake direction for exchanges)",
                "ub": "per-reaction upper flux bounds (secretion direction for exchanges)",
                "uₐ": "incoming uptake rate of resource a, floored at 0 and capped at poolₐ/(biomass·Δt); "
                "sets exchange lb_exch,a = -uₐ",
                "vₐ": "optimal exchange flux of resource a at the solution (signed)",
                "Δt": "interval over which fluxes are integrated (the input `interval`)",
                "Δbiomass": "biomass change this step = μ·biomass·Δt",
                "Δsubstrateₐ": "substrate change = vₐ·biomass·Δt; no uptake draws a pool below 0",
            },
            math=[
                r"\max_{v}\; c^{\mathsf{T}} v \quad \text{s.t.}\quad S\,v = 0,\; \mathrm{lb} \le v \le \mathrm{ub}",
                r"u_a = \min\!\big(\max(0, u_a),\; \max(0, \mathrm{pool}_a) / (\mathrm{biomass}\,\Delta t)\big),"
                r"\qquad \mathrm{lb}^{\mathrm{exch}}_a = -u_a",
                r"\mu = c^{\mathsf{T}} v^{\star}, \qquad \Delta\mathrm{biomass} = \mu\,\cdot\,\mathrm{biomass}\,\cdot\,\Delta t",
                r"\Delta\mathrm{substrate}_a = \max\!\big(v^{\star}_a\,\cdot\,\mathrm{biomass}\,\cdot\,\Delta t,\;"
                r" -\max(0, \mathrm{pool}_a)\big)",
            ],
            inputs={
                "uptakes": "Per-resource uptake rates uₐ (`map[float]`, ≥ 0); set exchange lower bounds, capped by "
                "supply. Also the Step's trigger.",
                "substrates": "Current substrate pools (`map[concentration]`); cap each uptake at what the pool can "
                "supply over the step. A pool at or below 0 supplies nothing.",
                "biomass": "Current biomass (`mass`); scales fluxes and growth into absolute deltas.",
                "interval": "Timestep Δt (`float`) emitted by the upstream temporal Process; deltas are zero when Δt ≤ 0.",
            },
            outputs={
                "substrates": "Per-resource substrate deltas Δsubstrateₐ (`map[count]`); no uptake exceeds the "
                "available pool.",
                "biomass": "Biomass delta Δbiomass = μ·biomass·Δt (`mass`).",
            },
            config={
                "model_file": "SBML filename / absolute path / cobrapy model name (e.g. \"textbook\") for the genome-scale model.",
                "substrate_update_reactions": "{resource_name: exchange_reaction_id} mapping each tracked resource to its exchange reaction.",
                "bounds": "{reaction_id: {lower, upper}} static flux-bound overrides applied at load (e.g. O2, ATPM).",
                "biomass_reaction": "Objective reaction id; defaults to the model's own objective when omitted.",
            },
            assumptions=[
                "Metabolism is at quasi-steady state within each step: S·v = 0 (no net internal metabolite accumulation).",
                "The LP maximizes a single linear biomass objective; a non-optimal solver status raises RuntimeError, "
                "except starvation (below).",
                "Starvation: an LP infeasible at the given uptakes but feasible with every tracked exchange opened to "
                "COBRApy's default bound is supply-limited (e.g. the uptake cannot meet ATPM once a substrate runs out); "
                "the step returns zero deltas (no growth, no consumption) instead of raising.",
                "Uptake rates set only exchange lower bounds (lb = -u), each capped at poolₐ/(biomass·Δt), so growth "
                "matches the substrate a pool can supply and no uptake draws a pool below 0. A pool already below 0 "
                "stays where it is. Two consumers of one pool are each capped by the whole pool, so between them "
                "they can overdraw it.",
                "Fluxes and growth are constant over the interval Δt (explicit forward-Euler integration of dynamic FBA).",
            ],
        )

    config_schema = {
        "model_file": "string",
        "substrate_update_reactions": "map[string]",
        "bounds": "map[bounds]",
        "biomass_reaction": "maybe[string]",
    }

    def initialize(self, config):
        self.substrate_rxns: Dict[str, str] = dict(config["substrate_update_reactions"])
        self.resources = list(self.substrate_rxns)
        self.model = _objective_model(config)

    def inputs(self):
        return {
            "uptakes": "map[float]",
            "substrates": "map[concentration]",
            "biomass": "mass",
            "interval": "float",
        }

    def triggers(self):
        return {"uptakes": "map[float]"}

    def outputs(self):
        return {
            "substrates": "map[count]",
            "biomass": "mass",
        }

    def update(self, state):
        return fba_deltas(
            self.model,
            self.substrate_rxns,
            state.get("uptakes", {}) or {},
            state.get("substrates", {}) or {},
            float(state.get("biomass", 0.0)),
            float(state.get("interval", 0.0)),
        )


class DynamicFBAProcess(Process):
    """Dynamic FBA as one temporal Process: Michaelis-Menten uptake, then the FBA solve, each interval.

    Each step it turns the current substrate concentrations into uptake rates
    (``mm_uptake_rates``) and hands them to ``fba_deltas``, which caps each at
    what its pool can supply, sets them as exchange lower bounds, solves the FBA
    LP and returns the biomass and substrate deltas over the Process's own
    interval: the same numbers the ``MichaelisMentenUptakeProcess`` -> ``FBAStep``
    composite computes, with the same cap and starvation behaviour (see
    ``FBAStep``).

    The two components differ in when their deltas apply. A Process's update is
    applied once per interval. A Step's is applied every time it fires, and a
    Step fires again when a wired input changes or a run is saved and loaded,
    which applies its deltas twice. compose-api therefore runs this class and
    refuses ``FBAStep``. It has the shape of spatio-flux's ``DynamicFBA``.

    config: ``FBAStep``'s, plus
        kinetic_params: {resource: [Km, Vmax]} for every tracked resource.
    """

    description = (
        "Dynamic FBA as one temporal Process: each interval, Michaelis-Menten uptake rates "
        "Vₐ = Vmaxₐ·Sₐ/(Kmₐ+Sₐ), each capped at what its pool can supply over the step, set the exchange lower "
        "bounds, COBRApy solves the FBA LP, and the growth rate and exchange fluxes are integrated over the "
        "interval into biomass and substrate deltas.\n"
        "   Δbiomass = μ·biomass·Δt;   Δsubstrateₐ = vₐ·biomass·Δt."
    )

    # kinetic_params: {resource: [Km, Vmax]} — typed as a map of two-float lists
    # (not an opaque `schema` passthrough) so the shape is visible; initialize()
    # still validates the exact pair-ness via kinetic_table().
    config_schema = {**FBAStep.config_schema, "kinetic_params": "map[list[float]]"}

    def initialize(self, config):
        self.substrate_rxns: Dict[str, str] = dict(config["substrate_update_reactions"])
        self.resources = list(self.substrate_rxns)
        self.kinetic_params = kinetic_table(self.resources, config.get("kinetic_params"), type(self).__name__)
        self.model = _objective_model(config)

    def inputs(self):
        return {
            "substrates": "map[concentration]",
            "biomass": "mass",
        }

    def outputs(self):
        return {
            "substrates": "map[count]",
            "biomass": "mass",
        }

    def update(self, state, interval):
        substrates = state.get("substrates", {}) or {}
        return fba_deltas(
            self.model,
            self.substrate_rxns,
            mm_uptake_rates(substrates, self.kinetic_params, self.resources),
            substrates,
            float(state.get("biomass", 0.0)),
            float(interval),
        )
