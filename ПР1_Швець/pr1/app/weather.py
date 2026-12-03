"""Модуль інтеграції із зовнішнім API погоди.

Це єдине місце застосунку, яке знає про HTTP: адреси сервісів, параметри
запиту, коди відповіді й формат JSON. Веб-рівень (`app/main.py`) отримує
звідси готовий результат або зрозумілу помилку і нічого не знає про
`requests`.

Функції нижче — заготовки. Реалізуйте їх самі, ухваливши по дорозі рішення
з розділу 4 практичної роботи:

* як передати параметри запиту, не склеюючи URL вручну;
* яке обмеження часу (timeout) поставити й що робити, коли воно спрацювало;
* чи однаково реагувати на помилку клієнта (4xx) і сервера (5xx);
* як повестися, коли міста не знайдено або у відповіді немає потрібних полів;
* що саме віддавати назовні при успіху і як позначати помилку.

Реальні відповіді обох сервісів збережено в папці `samples/` — подивіться їх
перед тим, як писати розбір відповіді.
"""

GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"


import requests

GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"


class WeatherError(Exception):
    """Помилка отримання погоди."""

    def __init__(self, message, status_code=502):
        self.message = message
        self.status_code = status_code
        super().__init__(message)


def find_city(name: str):
    """Знайти координати міста за його назвою."""

    if not name or not name.strip():
        raise WeatherError("Введіть назву міста.", 400)

    params = {
        "name": name.strip(),
        "count": 1,
        "language": "uk",
        "format": "json"
    }

    try:
        response = requests.get(
            GEOCODING_URL,
            params=params,
            timeout=10
        )
        response.raise_for_status()
        data = response.json()

    except requests.exceptions.Timeout:
        raise WeatherError("Час очікування відповіді перевищено.", 503)

    except requests.exceptions.ConnectionError:
        raise WeatherError("Не вдалося підключитися до сервісу погоди.", 503)

    except requests.exceptions.HTTPError:
        raise WeatherError("Помилка геокодування міста.", 502)

    except requests.exceptions.RequestException:
        raise WeatherError("Помилка під час запиту до сервісу.", 502)

    except ValueError:
        raise WeatherError("Сервіс повернув некоректні дані.", 502)

    if not isinstance(data, dict):
        raise WeatherError("Неправильний формат відповіді.", 502)

    results = data.get("results")

    if not results:
        raise WeatherError("Місто не знайдено.", 404)

    city = results[0]

    if "latitude" not in city or "longitude" not in city:
        raise WeatherError("У відповіді немає координат міста.", 502)

    return {
        "name": city.get("name", name),
        "country": city.get("country", ""),
        "latitude": city["latitude"],
        "longitude": city["longitude"]
    }


def get_current_weather(city: str):
    """Отримати поточну температуру та швидкість вітру."""

    location = find_city(city)

    params = {
        "latitude": location["latitude"],
        "longitude": location["longitude"],
        "current": "temperature_2m,wind_speed_10m"
    }

    try:
        response = requests.get(
            FORECAST_URL,
            params=params,
            timeout=10
        )
        response.raise_for_status()
        data = response.json()

    except requests.exceptions.Timeout:
        raise WeatherError("Час очікування відповіді перевищено.", 503)

    except requests.exceptions.ConnectionError:
        raise WeatherError("Не вдалося підключитися до сервісу погоди.", 503)

    except requests.exceptions.HTTPError:
        raise WeatherError("Помилка отримання прогнозу погоди.", 502)

    except requests.exceptions.RequestException:
        raise WeatherError("Помилка під час запиту до сервісу.", 502)

    except ValueError:
        raise WeatherError("Сервіс повернув некоректні дані.", 502)

    if not isinstance(data, dict):
        raise WeatherError("Неправильний формат відповіді.", 502)

    current = data.get("current")
    units = data.get("current_units", {})

    if not isinstance(current, dict):
        raise WeatherError("У відповіді немає поточних погодних даних.", 502)

    if "temperature_2m" not in current or "wind_speed_10m" not in current:
        raise WeatherError("Не вдалося отримати температуру або швидкість вітру.", 502)

    return {
        "city": location["name"],
        "country": location["country"],
        "temperature": current["temperature_2m"],
        "temperature_unit": units.get("temperature_2m", "°C"),
        "wind_speed": current["wind_speed_10m"],
        "wind_speed_unit": units.get("wind_speed_10m", "km/h")
    }
