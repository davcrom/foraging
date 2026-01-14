"""Unit tests for visualization utilities."""

import numpy as np
import pytest
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.axes import Axes

from foraging.environments import RestlessBanditEnv
from foraging.utils.visualization import plot_emission_grid


class TestPlotEmissionGrid:
    """Tests for plot_emission_grid visualization function."""

    def setup_method(self):
        """Close any open figures before each test."""
        plt.close("all")

    def teardown_method(self):
        """Close any open figures after each test."""
        plt.close("all")

    def test_returns_figure_axes_tuple(self):
        """AC1: Returns (Figure, Axes) tuple."""
        env = RestlessBanditEnv(n_sites=3, seed=42)
        result = plot_emission_grid(env)
        assert isinstance(result, tuple)
        assert len(result) == 2
        assert isinstance(result[0], Figure)
        assert isinstance(result[1], Axes)

    def test_heatmap_dimensions_match_n_sites(self):
        """AC2: Creates heatmap with n_sites rows and n_sites columns."""
        for n_sites in [2, 3, 5, 8]:
            env = RestlessBanditEnv(n_sites=n_sites, seed=42)
            fig, ax = plot_emission_grid(env)
            # Get the image data from the axes
            images = ax.get_images()
            assert len(images) == 1
            img_data = images[0].get_array()
            assert img_data.shape == (n_sites, n_sites)
            plt.close(fig)

    def test_diagonal_values_equal_p_active(self):
        """AC3: Diagonal entries show p_active value."""
        p_active = 0.9
        p_inactive = 0.1
        env = RestlessBanditEnv(
            n_sites=4, p_active=p_active, p_inactive=p_inactive, seed=42
        )
        fig, ax = plot_emission_grid(env)
        img_data = ax.get_images()[0].get_array()
        diagonal = np.diag(img_data)
        np.testing.assert_array_almost_equal(diagonal, np.full(4, p_active))
        plt.close(fig)

    def test_off_diagonal_values_equal_p_inactive(self):
        """AC4: Off-diagonal entries show p_inactive value."""
        p_active = 0.8
        p_inactive = 0.2
        env = RestlessBanditEnv(
            n_sites=3, p_active=p_active, p_inactive=p_inactive, seed=42
        )
        fig, ax = plot_emission_grid(env)
        img_data = ax.get_images()[0].get_array()
        # Check off-diagonal elements
        n = 3
        for i in range(n):
            for j in range(n):
                if i != j:
                    assert img_data[i, j] == pytest.approx(p_inactive)
        plt.close(fig)

    def test_colorbar_scale_zero_to_one(self):
        """AC5: Colorbar shows probability scale [0, 1]."""
        env = RestlessBanditEnv(n_sites=3, seed=42)
        fig, ax = plot_emission_grid(env)
        images = ax.get_images()
        assert len(images) == 1
        img = images[0]
        # Check that color limits are [0, 1]
        assert img.get_clim() == (0, 1)
        plt.close(fig)

    def test_axis_labels_present(self):
        """AC6: Axis labels show state (row) and site (column) indices."""
        env = RestlessBanditEnv(n_sites=4, seed=42)
        fig, ax = plot_emission_grid(env)
        # Check axis labels exist
        assert ax.get_xlabel() != ""
        assert ax.get_ylabel() != ""
        # Check tick labels are set for all sites
        xticks = ax.get_xticks()
        yticks = ax.get_yticks()
        # Should have ticks for each site
        assert len([t for t in xticks if 0 <= t < 4]) >= 4
        assert len([t for t in yticks if 0 <= t < 4]) >= 4
        plt.close(fig)

    def test_works_with_2_sites(self):
        """AC7: Works with minimum n_sites = 2."""
        env = RestlessBanditEnv(n_sites=2, seed=42)
        fig, ax = plot_emission_grid(env)
        img_data = ax.get_images()[0].get_array()
        assert img_data.shape == (2, 2)
        plt.close(fig)

    def test_works_with_8_sites(self):
        """AC7: Works with n_sites = 8."""
        env = RestlessBanditEnv(n_sites=8, seed=42)
        fig, ax = plot_emission_grid(env)
        img_data = ax.get_images()[0].get_array()
        assert img_data.shape == (8, 8)
        plt.close(fig)

    def test_respects_provided_axes(self):
        """AC8: Respects provided ax parameter (doesn't create new figure)."""
        env = RestlessBanditEnv(n_sites=3, seed=42)
        # Create our own figure and axes
        fig_provided, ax_provided = plt.subplots()
        fig_returned, ax_returned = plot_emission_grid(env, ax=ax_provided)
        # Should return the same axes we provided
        assert ax_returned is ax_provided
        assert fig_returned is fig_provided
        plt.close(fig_provided)

    def test_emission_matrix_structure_correct(self):
        """Verify the full emission matrix structure is correct."""
        p_active = 0.75
        p_inactive = 0.05
        n_sites = 5
        env = RestlessBanditEnv(
            n_sites=n_sites, p_active=p_active, p_inactive=p_inactive, seed=42
        )
        fig, ax = plot_emission_grid(env)
        img_data = ax.get_images()[0].get_array()

        # Build expected matrix
        expected = np.full((n_sites, n_sites), p_inactive)
        np.fill_diagonal(expected, p_active)

        np.testing.assert_array_almost_equal(img_data, expected)
        plt.close(fig)

    def test_custom_title(self):
        """Test that custom title is applied."""
        env = RestlessBanditEnv(n_sites=3, seed=42)
        custom_title = "My Custom Title"
        fig, ax = plot_emission_grid(env, title=custom_title)
        assert ax.get_title() == custom_title
        plt.close(fig)

    def test_default_title_generated(self):
        """Test that default title is auto-generated when not provided."""
        env = RestlessBanditEnv(n_sites=3, seed=42)
        fig, ax = plot_emission_grid(env)
        # Should have some non-empty title
        assert ax.get_title() != ""
        plt.close(fig)
