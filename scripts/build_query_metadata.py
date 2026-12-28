#!/usr/bin/env python3
"""Create query-table metadata with table name, description, column name, and column description."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT / "data" / "metadata" / "query"

QUERY_METADATA = [
    {
        "table_name": "company_employees-open_data",
        "table_description": "Company employee table with company name, website domain, founding year, industry, size range, locality, country, and LinkedIn URL. The prediction target is company employee count.",
        "columns": [
            ("name", "Company name, such as ibm, microsoft, or wells fargo."),
            ("domain", "Company website domain, such as ibm.com."),
            ("year founded", "Year the company was founded."),
            ("industry", "Company industry category."),
            ("size range", "Company employee size range."),
            ("locality", "Company locality or city string."),
            ("country", "Company country."),
            ("linkedin url", "Company LinkedIn URL."),
            ("target", "Prediction target: company employee count."),
        ],
    },
    {
        "table_name": "housing_prices-open_data",
        "table_description": "US housing price table with city, metro, county, and state identifiers. The prediction target is house price.",
        "columns": [
            ("RegionID", "Zillow region identifier."),
            ("SizeRank", "Region size rank."),
            ("City", "City name, such as New York or Buffalo."),
            ("RegionType", "Region type, such as city."),
            ("StateName", "State abbreviation, such as NY."),
            ("Code", "State code."),
            ("Metro", "Metro area name."),
            ("County", "County name, often ending with County, such as Queens County."),
            ("State", "State name, such as New York."),
            ("target", "Prediction target: house price."),
        ],
    },
    {
        "table_name": "movies-open_data",
        "table_description": "Movie metadata table with title, genres, budget, release date, runtime, and vote statistics. The prediction target is movie revenue.",
        "columns": [
            ("adult", "Whether the movie is marked adult."),
            ("budget", "Movie budget."),
            ("genres", "Movie genres."),
            ("id", "Movie identifier."),
            ("original_language", "Original language code."),
            ("original_title", "Original movie title."),
            ("popularity", "Movie popularity score."),
            ("production_companies", "Production companies."),
            ("production_countries", "Production countries."),
            ("release_date", "Release year or date."),
            ("runtime", "Movie runtime."),
            ("spoken_languages", "Spoken languages."),
            ("status", "Release status."),
            ("title", "Movie title, such as Toy Story."),
            ("video", "Whether the entry is a video release."),
            ("vote_average", "Average vote score."),
            ("vote_count", "Number of votes."),
            ("target", "Prediction target: movie revenue."),
        ],
    },
    {
        "table_name": "movies_vote-open_data",
        "table_description": "Movie metadata table with title, genres, budget, release date, runtime, and vote statistics. The prediction target is movie vote average.",
        "columns": [
            ("adult", "Whether the movie is marked adult."),
            ("budget", "Movie budget."),
            ("genres", "Movie genres."),
            ("id", "Movie identifier."),
            ("original_language", "Original language code."),
            ("original_title", "Original movie title."),
            ("popularity", "Movie popularity score."),
            ("production_companies", "Production companies."),
            ("production_countries", "Production countries."),
            ("release_date", "Release year or date."),
            ("runtime", "Movie runtime."),
            ("spoken_languages", "Spoken languages."),
            ("status", "Release status."),
            ("title", "Movie title, such as Toy Story."),
            ("video", "Whether the entry is a video release."),
            ("target", "Prediction target: movie vote average."),
            ("vote_count", "Number of votes."),
        ],
    },
    {
        "table_name": "schools-open_data",
        "table_description": "NYC school table with school identifier, school name, school type, and survey response rates. The prediction target is school class.",
        "columns": [
            ("col_to_embed", "School identifier, such as 01M015."),
            ("School Name", "School name, such as P.S. 015 Roberto Clemente."),
            ("School Type", "School type, such as ES or ES/MS."),
            ("Total Parent Response Rate (%)", "Parent survey response rate."),
            ("Total Teacher Response Rate (%)", "Teacher survey response rate."),
            ("Total Student Response Rate (%)", "Student survey response rate."),
            ("target", "Prediction target: school class."),
        ],
    },
    {
        "table_name": "schools",
        "table_description": "NYC school table with DBN, school name, school type, and survey response rates. The prediction target is school class.",
        "columns": [
            ("DBN", "School identifier, such as 01M015."),
            ("School Name", "School name, such as P.S. 015 Roberto Clemente."),
            ("School Type", "School type, such as ES or ES/MS."),
            ("Total Parent Response Rate (%)", "Parent survey response rate."),
            ("Total Teacher Response Rate (%)", "Teacher survey response rate."),
            ("Total Student Response Rate (%)", "Student survey response rate."),
            ("class", "Prediction target: school class."),
        ],
    },
    {
        "table_name": "us_accidents-open_data",
        "table_description": "US road accident table aggregated or recorded with county, state, zipcode, airport code, and weather fields. The prediction target is accident-related severity or count.",
        "columns": [
            ("target", "Prediction target for the accident task."),
            ("County", "County name, such as Montgomery."),
            ("Code", "State code, such as PA."),
            ("Severity", "Accident severity."),
            ("Zipcode", "Zip code."),
            ("Country", "Country code."),
            ("Airport_Code", "Nearby airport code."),
            ("Visibility(mi)", "Visibility in miles."),
            ("Weather_Condition", "Weather condition."),
            ("Sunrise_Sunset", "Day or night indicator."),
            ("Civil_Twilight", "Civil twilight indicator."),
            ("State", "State name, such as Pennsylvania."),
        ],
    },
    {
        "table_name": "us_elections-open_data",
        "table_description": "US election results table with state, county name, county FIPS, candidate, party, and vote totals. The prediction target is vote share by county.",
        "columns": [
            ("state", "State name, such as Alabama."),
            ("state_po", "State postal abbreviation, such as AL."),
            ("county_name", "County name without the word County, such as Autauga."),
            ("county_fips", "County FIPS code."),
            ("candidate", "Candidate name."),
            ("party", "Candidate party."),
            ("totalvotes", "Total votes."),
            ("target", "Prediction target: vote share."),
            ("yago3_col_to_embed", "County identifier aligned to YAGO, such as Autauga_County,_Alabama."),
        ],
    },
    {
        "table_name": "us_elections_dem-open_data",
        "table_description": "US Democratic election results table with state, county name, county FIPS, candidate, party, and vote totals. The prediction target is vote share by county.",
        "columns": [
            ("state", "State name, such as Alabama."),
            ("state_po", "State postal abbreviation, such as AL."),
            ("county_name", "County name without the word County, such as Autauga."),
            ("county_fips", "County FIPS code."),
            ("candidate", "Candidate name."),
            ("party", "Candidate party."),
            ("totalvotes", "Total votes."),
            ("target", "Prediction target: vote share."),
            ("yago3_col_to_embed", "County identifier aligned to YAGO, such as Autauga_County,_Alabama."),
        ],
    },
]


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    index = []
    for item in QUERY_METADATA:
        payload = {
            "table_name": item["table_name"],
            "table_description": item["table_description"],
            "columns": [
                {"column_name": name, "column_description": desc}
                for name, desc in item["columns"]
            ],
        }
        path = OUTPUT_DIR / f"{item['table_name']}.json"
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        index.append({"table_name": item["table_name"], "path": str(path), "n_columns": len(payload["columns"])})
    (OUTPUT_DIR / "index.json").write_text(json.dumps(index, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {len(QUERY_METADATA)} query metadata files to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
