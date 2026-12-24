from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


FINANCING_LIMIT = 140_000_000.0
PREMIUM_FIXED = 100_000.0
PREMIUM_LAYER = 25_000.0
PREMIUM_MEAN = 1.12
PREMIUM_STD = 0.20


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(
        path,
        sep=";",
        decimal=".",
        encoding="utf-8-sig",
        dtype=str,
    )


def read_numeric_csv(path: Path) -> pd.DataFrame:
    frame = read_csv(path)
    for column in frame.columns:
        try:
            frame[column] = pd.to_numeric(frame[column])
        except (TypeError, ValueError):
            pass
    return frame


def apply_annual_limit(
    transfer: np.ndarray, annual_limit: float | None
) -> np.ndarray:
    if annual_limit is None:
        return transfer
    if annual_limit < 0:
        raise ValueError("Yıllık limit negatif olamaz.")
    if annual_limit == 0:
        return np.zeros_like(transfer)
    total = float(transfer.sum())
    if total <= annual_limit:
        return transfer
    return transfer * (annual_limit / total)


def apply_layer(
    remaining: np.ndarray,
    layer_type: str,
    retention: float | None,
    limit: float | None,
    annual_limit: float | None,
    event_ids: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    retention = retention or 0.0
    limit = limit if limit is not None else float("inf")
    transfer = np.zeros_like(remaining)

    if layer_type == "ORANSAL":
        transfer = remaining * retention
        transfer = np.minimum(transfer, limit)
    elif layer_type == "RISK_XL":
        transfer = np.minimum(np.maximum(remaining - retention, 0.0), limit)
    elif layer_type == "OLAY_XL":
        for event_id in np.unique(event_ids):
            mask = event_ids == event_id
            event_remaining = float(remaining[mask].sum())
            event_transfer = min(max(event_remaining - retention, 0.0), limit)
            if event_remaining > 0:
                transfer[mask] = remaining[mask] * event_transfer / event_remaining
    elif layer_type == "AGREGAT_XL":
        total_remaining = float(remaining.sum())
        aggregate_transfer = min(
            max(total_remaining - retention, 0.0), limit
        )
        if total_remaining > 0:
            transfer = remaining * aggregate_transfer / total_remaining
    else:
        raise ValueError(f"Desteklenmeyen katman türü: {layer_type}")

    transfer = apply_annual_limit(transfer, annual_limit)
    return transfer, remaining - transfer


def calculate_program(
    details: pd.DataFrame,
    contract: pd.DataFrame,
    premium: float,
) -> pd.DataFrame:
    required = {"senaryo_id", "hasar_no", "olay_id", "net_kayip_tl"}
    missing = required - set(details.columns)
    if missing:
        raise ValueError(f"Detay tablosunda eksik alanlar: {sorted(missing)}")

    scenario_ids = sorted(details["senaryo_id"].unique())
    result_rows: list[dict[str, float | str]] = []

    for scenario_id in scenario_ids:
        scenario = details.loc[
            details["senaryo_id"] == scenario_id
        ].copy()
        remaining = scenario["net_kayip_tl"].to_numpy(dtype=float)
        event_ids = scenario["olay_id"].to_numpy(dtype=str)
        transfers = np.zeros_like(remaining)

        for _, layer in contract.sort_values("katman_no").iterrows():
            layer_type = str(layer["katman_turu"])
            if layer_type == "YOK":
                continue
            retention = (
                float(layer["saklama_payi_tl"])
                if pd.notna(layer["saklama_payi_tl"])
                else None
            )
            limit = (
                float(layer["katman_limiti_tl"])
                if pd.notna(layer["katman_limiti_tl"])
                else None
            )
            annual_limit = (
                float(layer["yillik_limit_tl"])
                if pd.notna(layer["yillik_limit_tl"])
                else None
            )

            if layer_type == "ORANSAL":
                retention = float(layer["devredilen_oran"])

            layer_transfer, remaining = apply_layer(
                remaining,
                layer_type,
                retention,
                limit,
                annual_limit,
                event_ids,
            )
            transfers += layer_transfer

        result_rows.append(
            {
                "senaryo_id": scenario_id,
                "reasurans_oncesi_net_kayip_tl": float(
                    scenario["net_kayip_tl"].sum()
                ),
                "reasurans_tahsilati_tl": float(transfers.sum()),
                "sirkette_kalan_kayip_tl": float(remaining.sum()),
                "program_primi_tl": premium,
                "toplam_maliyet_tl": float(remaining.sum() + premium),
            }
        )

    return pd.DataFrame(result_rows)


def metric_table(
    program_results: pd.DataFrame,
    scenario_summary: pd.DataFrame,
) -> dict[str, float | int]:
    losses = program_results["sirkette_kalan_kayip_tl"].to_numpy()
    totals = program_results["toplam_maliyet_tl"].to_numpy()
    weights = scenario_summary.set_index("senaryo_id").loc[
        program_results["senaryo_id"], "agirlik"
    ].to_numpy()
    order = np.argsort(losses)[::-1]
    tail_count = int(np.ceil(0.01 * len(losses)))
    exceedance = totals > FINANCING_LIMIT

    return {
        "senaryo_sayisi": int(len(losses)),
        "beklenen_sirkette_kalan_kayip_tl": float(
            np.sum(weights * losses)
        ),
        "beklenen_toplam_maliyet_tl": float(np.sum(weights * totals)),
        "medyan_sirkette_kalan_kayip_tl": float(
            np.quantile(losses, 0.50, method="inverted_cdf")
        ),
        "p95_sirkette_kalan_kayip_tl": float(
            np.quantile(losses, 0.95, method="inverted_cdf")
        ),
        "p99_sirkette_kalan_kayip_tl": float(
            np.quantile(losses, 0.99, method="inverted_cdf")
        ),
        "azami_sirkette_kalan_kayip_tl": float(losses.max()),
        "en_yuksek_yuzde_1_ortalama_tl": float(
            losses[order[:tail_count]].mean()
        ),
        "finansman_asim_adedi": int(exceedance.sum()),
        "finansman_asim_olasiligi": float(
            np.sum(weights[exceedance])
        ),
    }


def build_custom_contract() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "katman_no": 1,
                "katman_turu": "OLAY_XL",
                "kapsam": "TUMU",
                "devredilen_oran": np.nan,
                "saklama_payi_tl": 10_000_000.0,
                "katman_limiti_tl": 100_000_000.0,
                "yillik_limit_tl": 120_000_000.0,
            },
            {
                "katman_no": 2,
                "katman_turu": "AGREGAT_XL",
                "kapsam": "TUMU",
                "devredilen_oran": np.nan,
                "saklama_payi_tl": 120_000_000.0,
                "katman_limiti_tl": 80_000_000.0,
                "yillik_limit_tl": np.nan,
            },
        ]
    )


def bootstrap_summary(
    program_results: dict[str, pd.DataFrame],
    design_ids: list[str],
) -> pd.DataFrame:
    rng = np.random.default_rng(40503)
    rows: list[dict[str, float | str]] = []
    sample_count = 5000
    sample_size = 400

    for design_id in design_ids:
        result = program_results[design_id]
        retained = result["sirkette_kalan_kayip_tl"].to_numpy()
        totals = result["toplam_maliyet_tl"].to_numpy()
        p99_samples = np.empty(sample_count)
        expected_samples = np.empty(sample_count)

        for sample_index in range(sample_count):
            indices = rng.integers(0, sample_size, sample_size)
            p99_samples[sample_index] = np.quantile(
                retained[indices], 0.99, method="inverted_cdf"
            )
            expected_samples[sample_index] = totals[indices].mean()

        rows.append(
            {
                "tasarim_id": design_id,
                "p99_alt_95": float(np.quantile(p99_samples, 0.025)),
                "p99_ust_95": float(np.quantile(p99_samples, 0.975)),
                "beklenen_maliyet_alt_95": float(
                    np.quantile(expected_samples, 0.025)
                ),
                "beklenen_maliyet_ust_95": float(
                    np.quantile(expected_samples, 0.975)
                ),
            }
        )

    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    data = args.data
    output = args.output
    output.mkdir(parents=True, exist_ok=True)

    scenario_summary = read_numeric_csv(
        data / "fiyatlama_senaryolari.csv"
    )
    details = read_numeric_csv(data / "fiyatlama_hasar_detaylari.csv")
    details["net_kayip_tl"] = (
        details["tazminat_tl"] - details["geri_kazanim_tl"]
    )

    if len(scenario_summary) != 400:
        raise ValueError("400 senaryo bekleniyor.")
    if not np.isclose(scenario_summary["agirlik"].sum(), 1.0):
        raise ValueError("Senaryo ağırlıkları toplamı 1 değil.")

    detail_sums = details.groupby("senaryo_id", sort=False)[
        "net_kayip_tl"
    ].sum()
    scenario_net = scenario_summary.set_index("senaryo_id")[
        "reasurans_oncesi_net_kayip_tl"
    ]
    if not np.allclose(detail_sums.reindex(scenario_net.index), scenario_net):
        raise ValueError("Detay toplamları senaryo net kayıplarıyla uyuşmuyor.")

    offer_rows = read_numeric_csv(data / "reasurans_teklifleri.csv")
    program_results: dict[str, pd.DataFrame] = {}
    metric_rows: list[dict[str, float | int | str]] = []

    for offer_id in sorted(offer_rows["teklif_id"].unique()):
        contract = offer_rows.loc[
            offer_rows["teklif_id"] == offer_id
        ].copy()
        premium = float(
            contract["program_primi_tl"].dropna().iloc[0]
        )
        result = calculate_program(details, contract, premium)
        program_results[offer_id] = result
        metrics = metric_table(result, scenario_summary)
        metric_rows.append({"tasarim_id": offer_id, **metrics})

    custom_contract = build_custom_contract()
    custom_contract["program_primi_tl"] = np.nan
    custom_contract["teklif_id"] = "KENDI_01"
    custom_transfer = calculate_program(
        details,
        custom_contract,
        0.0,
    )
    custom_weighted = custom_transfer.merge(
        scenario_summary[["senaryo_id", "agirlik"]],
        on="senaryo_id",
        how="left",
        validate="one_to_one",
    )
    custom_mean = float(
        np.average(
            custom_weighted["reasurans_tahsilati_tl"],
            weights=custom_weighted["agirlik"],
        )
    )
    custom_variance = float(
        np.average(
            (
                custom_weighted["reasurans_tahsilati_tl"] - custom_mean
            )
            ** 2,
            weights=custom_weighted["agirlik"],
        )
    )
    custom_std = float(np.sqrt(custom_variance))
    custom_premium = (
        PREMIUM_FIXED
        + PREMIUM_LAYER * len(custom_contract)
        + PREMIUM_MEAN * custom_mean
        + PREMIUM_STD * custom_std
    )
    custom_result = calculate_program(
        details,
        custom_contract,
        custom_premium,
    )
    program_results["KENDI_01"] = custom_result
    metric_rows.append(
        {
            "tasarim_id": "KENDI_01",
            **metric_table(custom_result, scenario_summary),
        }
    )

    comparison = pd.DataFrame(metric_rows)
    comparison["referans_primi_tl"] = [
        float(
            offer_rows.loc[
                offer_rows["teklif_id"] == design, "program_primi_tl"
            ].dropna().iloc[0]
        )
        if design != "KENDI_01"
        else custom_premium
        for design in comparison["tasarim_id"]
    ]
    comparison.to_csv(
        output / "karsilastirma.csv",
        sep=";",
        decimal=",",
        index=False,
        float_format="%.2f",
    )

    common_details = details.loc[
        details["olay_id"].astype(str).str.startswith("O")
    ].copy()
    common_scenario = common_details.groupby("senaryo_id")[
        "net_kayip_tl"
    ].sum()
    common_event = common_details.groupby(["senaryo_id", "olay_id"])[
        "net_kayip_tl"
    ].sum()
    max_event = common_event.groupby(level="senaryo_id").max()
    scenario_net = scenario_summary.set_index("senaryo_id")[
        "reasurans_oncesi_net_kayip_tl"
    ]
    common_share = common_scenario / scenario_net
    max_event_share = max_event / scenario_net
    common_rows = [
        {
            "metrik": "ortak_olayli_senaryo_sayisi",
            "deger": int(common_scenario.count()),
        },
        {
            "metrik": "ortak_olay_kayip_payi_ortalama",
            "deger": float(common_share.mean()),
        },
        {
            "metrik": "ortak_olay_kayip_payi_en_yuksek",
            "deger": float(common_share.max()),
        },
        {
            "metrik": "tek_ortak_olay_kayip_payi_ortalama",
            "deger": float(max_event_share.mean()),
        },
        {
            "metrik": "tek_ortak_olay_kayip_payi_en_yuksek",
            "deger": float(max_event_share.max()),
        },
        {
            "metrik": "genis_afet_senaryo_sayisi",
            "deger": int(
                (scenario_summary["genis_afet_adedi"] > 0).sum()
            ),
        },
    ]
    pd.DataFrame(common_rows).to_csv(
        output / "ortak_olay_ozeti.csv",
        sep=";",
        decimal=",",
        index=False,
        float_format="%.6f",
    )

    bootstrap = bootstrap_summary(
        program_results,
        ["R00", "R05", "KENDI_01"],
    )
    bootstrap.to_csv(
        output / "bootstrap_guven_araligi.csv",
        sep=";",
        decimal=",",
        index=False,
        float_format="%.2f",
    )

    custom_contract.to_csv(
        output / "anlasma_tasarimi.csv",
        sep=";",
        decimal=",",
        index=False,
        float_format="%.6f",
    )

    for design, result in program_results.items():
        result.to_csv(
            output / f"{design}_senaryo_sonuclari.csv",
            sep=";",
            decimal=",",
            index=False,
            float_format="%.2f",
        )

    validation = {
        "senaryo_sayisi": 400,
        "detay_satir_sayisi": int(len(details)),
        "agizlik_toplami": float(scenario_summary["agirlik"].sum()),
        "detay_scenario_net_dogrulandi": True,
        "custom_premium_tl": custom_premium,
        "custom_mean_transfer_tl": custom_mean,
        "custom_population_std_tl": custom_std,
    }
    (output / "validation.json").write_text(
        json.dumps(validation, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
