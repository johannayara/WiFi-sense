"""Tune ResNet1D with the density-map DEM localization objective."""

from search import main


if __name__ == "__main__":
    main("density_dem_resnet1d")
