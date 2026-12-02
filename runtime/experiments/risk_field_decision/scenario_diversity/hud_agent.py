"""Publish applied decision telemetry without advancing the simulator."""
import json
import os
from pathlib import Path

from team_code.pnp_agent_e2e import PnP_Agent
from srunner.scenariomanager.carla_data_provider import CarlaDataProvider
from hud_output import publish


def get_entry_point():
    return 'HudAgent'


class HudAgent(PnP_Agent):
    def run_step(self, input_data, timestamp):
        control = super().run_step(input_data, timestamp)
        publish(self)
        return control
