import csv
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.error import URLError
from urllib.parse import urlencode
from urllib.request import urlopen


NMDB_URL = "https://www.nmdb.eu/nest/draw_graph.php"
START_UTC = datetime(2024, 5, 9, tzinfo=timezone.utc)
END_UTC = datetime(2024, 5, 14, 23, 59, tzinfo=timezone.utc)
OUTPUT_PATH = Path(__file__).with_name("data.csv")
COUNTS_PATH = OUTPUT_PATH.with_name("counts.txt")


def main():
    params = {
        "wget": 1,
        "stations[]": "OULU",
        "output": "ascii",
        "tabchoice": "revori",
        "dtype": "corr_for_efficiency",
        "tresolution": 0,
        "yunits": 0,
        "date_choice": "bydate",
        "display_null": 1,
    }
    for prefix, date in (("start", START_UTC), ("end", END_UTC)):
        params.update(
            {
                f"{prefix}_year": date.year,
                f"{prefix}_month": date.month,
                f"{prefix}_day": date.day,
                f"{prefix}_hour": date.hour,
                f"{prefix}_min": date.minute,
            }
        )

    with urlopen(f"{NMDB_URL}?{urlencode(params)}", timeout=60) as response:
        data = response.read().decode("utf-8")

    if not re.search(r"^#\s*ORIGINAL RES:\s*1 min\s*$", data, re.MULTILINE):
        raise ValueError("NMDB не подтвердил исходное разрешение в одну минуту.")
    if not re.search(r"^#\s*AVERAGING:\s*No\s*$", data, re.MULTILINE):
        raise ValueError("NMDB не подтвердил отсутствие усреднения.")

    rows = re.findall(
        r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2});([^\r\n]*)",
        data,
        flags=re.MULTILINE,
    )
    minute = timedelta(minutes=1)
    expected_count = (END_UTC - START_UTC) // minute + 1
    if len(rows) != expected_count:
        raise ValueError(f"Получено {len(rows)} строк, ожидалось {expected_count}.")

    records = []
    for index, (timestamp, count_rate) in enumerate(rows):
        expected_time = START_UTC + index * minute
        if timestamp != expected_time.strftime("%Y-%m-%d %H:%M:%S"):
            raise ValueError(f"Ожидалась минута {expected_time}, получено {timestamp}.")
        count_rate = count_rate.strip()
        value = None if count_rate.lower() in ("", "null") else float(count_rate)
        records.append((expected_time.isoformat(sep=" "), value))

    with OUTPUT_PATH.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("date_utc", "count_rate_cps"))
        writer.writerows(records)

    with COUNTS_PATH.open("w", encoding="utf-8") as file:
        for _, value in records:
            count = "NaN" if value is None else str(value)
            file.write(f"{count}\n")

    missing_count = sum(value is None for _, value in records)
    print(f"Сохранено {len(records)} минутных записей, пропусков: {missing_count}.")
    print(OUTPUT_PATH)
    print(COUNTS_PATH)


if __name__ == "__main__":
    try:
        main()
    except (URLError, OSError, ValueError) as error:
        raise SystemExit(f"Ошибка выгрузки NMDB: {error}") from error
