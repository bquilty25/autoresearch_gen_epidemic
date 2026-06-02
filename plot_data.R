# plot_data.R — Visualise the synthetic enterovirus outbreak dataset using tidyverse.
#
# Produces figures/plots.png with four panels:
#   1. Total daily new cases & deaths (all strata combined)
#   2. Daily new cases by strain
#   3. Daily new cases by region
#   4. Daily new cases by age group
#
# Usage:
#   Rscript plot_data.R [--data-dir DIR] [--out FILE]

library(tidyverse)
library(patchwork)
if (!requireNamespace("RcppTOML", quietly = TRUE)) {
    install.packages("RcppTOML", repos = "https://cloud.r-project.org", quiet = TRUE)
}
library(RcppTOML)

# ── Load shared parameters ────────────────────────────────────────────────────
p <- parseTOML("params.toml")

# ── CLI args ──────────────────────────────────────────────────────────────────
args <- commandArgs(trailingOnly = TRUE)
data_dir <- "data"
out_file <- "figures/plots.png"

for (i in seq_along(args)) {
    if (args[i] == "--data-dir" && i < length(args)) data_dir <- args[i + 1]
    if (args[i] == "--out" && i < length(args)) out_file <- args[i + 1]
}

dir.create(dirname(out_file), showWarnings = FALSE, recursive = TRUE)

# ── Load data ─────────────────────────────────────────────────────────────────
message("Loading data...")
df <- read_csv(
    file.path(data_dir, "dataset.csv"),
    col_types = cols(
        day        = col_integer(),
        region     = col_character(),
        age_group  = col_character(),
        strain     = col_character(),
        new_cases  = col_double(),
        new_deaths = col_double()
    )
)

# ── Day → date (Day 1 = base_date from params.toml) ─────────────────────────
base_date <- as.Date(p$simulation$base_date)
df <- df |> mutate(date = base_date + (day - 1))

# Ordered factor levels for age groups
age_levels <- c("0-4", "5-14", "15-44", "45-64", "65-74", "75+")
df <- df |> mutate(age_group = factor(age_group, levels = age_levels))

# ── Shared theme ──────────────────────────────────────────────────────────────
theme_ep <- function(...) {
    theme_bw(base_size = 11) +
        theme(
            panel.grid.minor  = element_blank(),
            strip.background  = element_rect(fill = "#f0f0f0", colour = "grey70"),
            legend.position   = "bottom",
            ...
        )
}

# ── Panel 1: total daily cases & deaths ───────────────────────────────────────
daily_total <- df |>
    group_by(date) |>
    summarise(cases = sum(new_cases), deaths = sum(new_deaths), .groups = "drop") |>
    pivot_longer(c(cases, deaths), names_to = "metric", values_to = "count")

p1 <- ggplot(daily_total, aes(date, count, colour = metric)) +
    geom_line(linewidth = 0.6) +
    scale_colour_manual(
        values = c(cases = "#2196F3", deaths = "#F44336"),
        labels = c(cases = "New cases", deaths = "New deaths")
    ) +
    scale_x_date(date_breaks = "3 months", date_labels = "%b\n%Y") +
    scale_y_continuous(labels = scales::comma) +
    labs(title = "Total daily incidence", x = NULL, y = "Count", colour = NULL) +
    theme_ep()

# ── Panel 2: daily cases by strain ────────────────────────────────────────────
daily_strain <- df |>
    group_by(date, strain) |>
    summarise(cases = sum(new_cases), .groups = "drop")

p2 <- ggplot(daily_strain, aes(date, cases, colour = strain)) +
    geom_line(linewidth = 0.6) +
    scale_colour_manual(
        values = c(strain_1 = "#4CAF50", strain_2 = "#FF9800"),
        labels = c(strain_1 = "Strain 1", strain_2 = "Strain 2")
    ) +
    scale_x_date(date_breaks = "3 months", date_labels = "%b\n%Y") +
    scale_y_continuous(labels = scales::comma) +
    labs(title = "Daily cases by strain", x = NULL, y = "New cases", colour = NULL) +
    theme_ep()

# ── Panel 3: daily cases by region ────────────────────────────────────────────
daily_region <- df |>
    group_by(date, region) |>
    summarise(cases = sum(new_cases), .groups = "drop")

p3 <- ggplot(daily_region, aes(date, cases, colour = region)) +
    geom_line(linewidth = 0.45, alpha = 0.85) +
    scale_x_date(date_breaks = "6 months", date_labels = "%b\n%Y") +
    scale_y_continuous(labels = scales::comma) +
    scale_colour_viridis_d(option = "turbo") +
    labs(title = "Daily cases by region", x = NULL, y = "New cases", colour = NULL) +
    guides(colour = guide_legend(nrow = 2, byrow = TRUE)) +
    theme_ep()

# ── Panel 4: daily cases by age group ────────────────────────────────────────
daily_age <- df |>
    group_by(date, age_group) |>
    summarise(cases = sum(new_cases), .groups = "drop")

p4 <- ggplot(daily_age, aes(date, cases, colour = age_group)) +
    geom_line(linewidth = 0.55) +
    scale_x_date(date_breaks = "3 months", date_labels = "%b\n%Y") +
    scale_y_continuous(labels = scales::comma) +
    scale_colour_brewer(palette = "Dark2") +
    labs(title = "Daily cases by age group", x = NULL, y = "New cases", colour = "Age group") +
    theme_ep()

# ── Combine & save ────────────────────────────────────────────────────────────
message("Rendering plots...")
emerge_day <- as.integer(p$strain2$emerge_day)
combined <- (p1 | p2) / (p3 | p4) +
    plot_annotation(
        title = "Synthetic enterovirus outbreak — multi-strain, age-structured, regional",
        caption = sprintf(
            "Day 0 = %s  |  Strain 2 emerges ~day %d  |  Seed: London",
            format(base_date, "%1 %B %Y"), emerge_day
        )
    )

ggsave(out_file, combined, width = 16, height = 10, dpi = 150)
message("Saved: ", out_file)
