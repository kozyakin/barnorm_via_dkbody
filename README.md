# Barabanov norms via Dranishnikov-Konyagin bodies

Здесь собраны скрипты на языке Python, предназначенные для построения норм Барабанова наборов 2x2 матриц с использованием тел Дранишникова-Конягина, а также вычисления связанных с ними характеристик:

- совместного/обобщенного спектрального радиуса набора матриц,
- вычисления поляр многогранных тел.

Для построения норм Барабанова применяется вторая модификация алгоритма max-релаксации, описанного в препринте [arXiv:2112.00391](https://arxiv.org/abs/2112.00391). Улучшение реализации алгоритма по сравнению с тестовым примером, описанным в [arXiv:2112.00391](https://arxiv.org/abs/2112.00391), достигается за счет предварительного вычисления тел Дранишникова-Конягина для рассматриваемого множества матриц и последующего вычисленя поляры от полученного тела Дранишникова-Конягина для получения единичного шара нормы Барабанова. Такая процедура позволяет освободиться от требования обратимости рассматриваемых матриц, присутствовавшего в реализации  [arXiv:2112.00391](https://arxiv.org/abs/2112.00391) алгоритма max-релаксации. При вычислении геометрических характеристик полигональных множеств в двумерном случае использовался пакет ``shapely`` в языке Python, а в многомерном случае --- пакет ``pyhull``.

Основными в предлагаемом наборе скриптов являются

## barnorm\_v1.py

Этот скрипт jоригинальной версии алгоритма max-релаксации  (без использования тел  Дранишникова-Конягина).

## barnorm\_v2.py

 Это скрипт второй модификации алгоритма max-релаксации (с использованием тел  Дранишникова-Конягина).

## polar_shapely.py & polar_pyhull.py 

Скрипты вычисления поляры полигонального множества.

## PDF-файлы

В данных файлах представлены примеры работы рассматриваемых скриптов.

---

Here are collected Python scripts designed to construct Barabanov norms of 2x2 matrix sets using Dranishnikov-Konyagin bodies, as well as to calculate the related characteristics:

- joint/generalized spectral radius of a matrix set,
- calculation of polars of polyhedral bodies.

To construct Barabanov norms, the second modification of the max-relaxation algorithm described in the preprint [arXiv:2112.00391](https://arxiv.org/abs/2112.00391) is used. The algorithm implementation is improved compared to the test example described in [arXiv:2112.00391](https://arxiv.org/abs/2112.00391) by pre-computing the Dranishnikov-Konyagin bodies for the set of matrices under consideration and then calculating the polar of the resulting Dranishnikov-Konyagin body to obtain the unit ball of the Barabanov norm. This procedure eliminates the requirement for the invertibility of the matrices under consideration, which was present in the implementation of [arXiv:2112.00391](https://arxiv.org/abs/2112.00391) of the max-relaxation algorithm. When calculating the geometric characteristics of polygonal sets in the two-dimensional case, the ``shapely`` package in Python was used, and in the multidimensional case, the ``pyhull`` package was used.

The main scripts in the proposed set are

## barnorm\_v1.py

This script is the original version of the max-relaxation algorithm (without using Dranishnikov-Konyagin bodies).

## barnorm\_v2.py

This is a script of the second modification of the max-relaxation algorithm (using Dranishnikov-Konyagin bodies).

## polar_shapely.py & polar_pyhull.py 

Scripts for calculating the polar of a polygonal set.

## PDF files

These files contain examples of the operation of the scripts in question.
