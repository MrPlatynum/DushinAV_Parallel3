# Лабораторная работа № 3

## Параллельная реализация метода сопряжённых градиентов для решения СЛАУ

| Студент | Группа | Дисциплина |
|---|---|---|
| Душин Александр Владимирович | ПИН-м-о-26-1 | Параллельные вычисления |

Решение переопределённой системы $A x = b$ (задача наименьших квадратов) методом сопряжённых градиентов
в двух параллельных версиях: полной (программа 3-1, векторы распределены по процессам) и упрощённой
(программа 3-2, векторы целиком на каждом процессе). Есть регуляризация Тихонова и ранняя остановка.
Отчёт с описанием алгоритмов, замерами и анализом: [report.md](report.md).

## Установка

Windows (MPI ставится в виртуальное окружение пакетом Intel MPI `impi-rt` из `requirements-dev.txt`):

```bat
py -3.13 -m venv .venv
.venv\Scripts\pip install -r requirements.txt -r requirements-dev.txt
set PATH=%CD%\.venv\Library\bin;%CD%\.venv\Scripts;%PATH%
```

В PowerShell последняя строка выглядит так:

```powershell
$env:PATH = "$PWD\.venv\Library\bin;$PWD\.venv\Scripts;$env:PATH"
```

Linux / WSL2:

```bash
sudo apt install openmpi-bin libopenmpi-dev
python3 -m pip install -r requirements.txt -r requirements-dev.txt
```

## Запуск

Команды выполняются из каталога `lab3/`.

```bash
mpiexec -n 4 python src/cg_full.py
mpiexec -n 4 python src/cg_simple.py
```

Без аргументов программы решают систему 1000×500 из `data/` (не больше $N = 500$ итераций; на этих
данных невязка доходит до уровня ошибок округления за 92 итерации, и метод останавливается), сверяют ответ
с `numpy.linalg.lstsq` и печатают время цикла метода (отдельно — время обменов MPI).
Результат пишется в `Results_full.dat` / `Results_simple.dat` в текущем каталоге.

Параметры:

| Параметр | Значение |
|---|---|
| `--data-dir` | каталог с `in.dat`, `AData.dat`, `bData.dat` (по умолчанию `data`) |
| `--output` | файл для решения $x$ |
| `--alpha` | параметр регуляризации Тихонова (по умолчанию 0); при `alpha > 0` ответ сверяется с `solve(A.T A + alpha I, A.T b)` |
| `--tol` | ранняя остановка при $\lVert r \rVert < tol \cdot \lVert r_0 \rVert$ (по умолчанию 0 — до $N$ итераций или до уровня ошибок округления) |
| `--maxiter` | наибольшее число итераций (по умолчанию $N$) |

```bash
mpiexec -n 4 python src/cg_full.py --tol 1e-8
mpiexec -n 4 python src/cg_simple.py --alpha 10
mpiexec -n 8 python src/cg_full.py --data-dir data/uneven_7x5
```

Формат данных: `in.dat` — `N`, затем `M`; `AData.dat` — $M \cdot N$ чисел по строкам матрицы;
`bData.dat` — $M$ чисел. Новый набор: $b = A x_{true}$ + шум, где $x_{true}[i] = \sin \frac{2\pi i}{N}$:

```bash
python scripts/generate_data.py --M 2000 --N 1000 --noise 0.01 --out data/custom
mpiexec -n 4 python src/cg_full.py --data-dir data/custom
```

## Проверки и замеры

```bash
flake8 src/ scripts/ --max-line-length=120 && black --check src/ scripts/ && mypy src/ scripts/ --ignore-missing-imports
python scripts/benchmark.py
python scripts/studies.py
```

`benchmark.py` запускает `mpiexec` на 1, 2, 4 и 8 процессах (если `mpiexec` нет в `PATH`, путь к нему
задаётся переменной `MPIEXEC`) и перезаписывает `report/performance.csv`, `report/raw_timings.json`
и `report/scaling.png`. `studies.py` (дополнительное задание: ранняя остановка и регуляризация) запускается
без `mpiexec` и перезаписывает `report/convergence.png`, `report/regularization.png`, `report/*.csv`
и `report/studies.json`. Прогоны занимают несколько минут; на время замеров лучше закрыть тяжёлые программы.
Числа в `report.md` после этого нужно обновить вручную.
