# Predicción de nivel de ingresos — Adult / Census Income

Práctica de **Aprendizaje Automático** — Entrega final

## Autores

- César Mata Rodríguez — cesar.mata@cunef.edu
- Ángel Piédrola García — angel.piedrola@cunef.edu
- Alberto de Mingo Martín — alberto.demingo@cunef.edu
- Roberto Pascua Fernández — roberto.pascua@cunef.edu

**Repositorio:** https://github.com/cesarmata1/Practica_Grupal_Aprendizaje_Automatico

---

## Estructura del proyecto

```
├── README.md
├── data                      <- adult.data (fichero original de UCI) y train.csv / test.csv (los crea el notebook 01)
├── docs                      <- (vacía)
├── html                      <- Los notebooks guardados como HTML
├── images                    <- (vacía: los gráficos están en los notebooks)
├── models                    <- modelo_final.joblib (lo crea el notebook 03)
├── notebooks
│   ├── 00_EDA_adult.ipynb                  <- Análisis exploratorio (primera entrega corregida)
│   ├── 01_preparacion_y_variables.ipynb    <- Limpieza, separación train/test, variables nuevas y selección
│   ├── 02_modelado.ipynb                   <- Modelo base, candidatos, hiperparámetros y umbral
│   └── 03_evaluacion_final.ipynb           <- Entrenamiento final y evaluación en test
└── reports                   <- (vacía)
```

## Cómo ejecutarlo

1. Clonar el repositorio:
   ```bash
   git clone https://github.com/cesarmata1/Practica_Grupal_Aprendizaje_Automatico.git
   ```
2. Instalar las librerías:
   ```bash
   pip install pandas numpy matplotlib seaborn scikit-learn joblib jupyter
   ```
3. Ejecutar los notebooks de la carpeta `notebooks` **en orden** (00 → 03). Los datos ya están en `data`; si faltaran, se descargan de https://archive.ics.uci.edu/dataset/2/adult.

---

## Problema de negocio

Muchas empresas, como bancos o aseguradoras, necesitan saber si un cliente tiene ingresos altos, pero es un dato que la gente no suele dar o que cuesta conseguir (hay que pedir nóminas o declaraciones). Sin embargo, otros datos como la edad, los estudios o el trabajo son mucho más fáciles de obtener.

Queremos **predecir si una persona gana más de 50.000 dólares al año** a partir de esos datos.

### Cómo se usaría

Un banco usaría el modelo para decidir a qué clientes ofrecer un producto para rentas altas (una tarjeta premium, por ejemplo). El modelo da a cada cliente una probabilidad, y se contacta a los que superan un umbral. A los interesados se les piden después los papeles: el modelo solo decide a quién llamar, no concede nada.

### Qué errores cuestan más

- **Falso negativo:** no ofrecer el producto a alguien que gana más de 50K. Perdemos un buen cliente.
- **Falso positivo:** ofrecerlo a alguien que no cumple. Solo cuesta la llamada y revisar sus papeles.

Perder un buen cliente cuesta más, así que suponemos que **un falso negativo cuesta 3 veces más que un falso positivo**.

### Otras soluciones

- **Pedir la nómina a todo el mundo:** es exacto, pero caro y molesto para el cliente.
- **Modelos de las empresas de crédito**, como [Income Insight de Experian](https://www.experian.com/consumer-information/income-insight): estiman los ingresos con el historial de crédito, pero son de pago y solo sirven si la persona tiene historial.
- **Open banking:** ver los movimientos de la cuenta, pero necesita el permiso de cada cliente antes.

Nuestro modelo solo necesita datos básicos y es fácil de explicar.

### Sexo y raza

**No los usamos en el modelo.** Decidir a quién ofrecer un producto financiero según el sexo o la raza es discriminatorio: en EE. UU. lo prohíbe la *Equal Credit Opportunity Act* ([CFPB](https://www.consumerfinance.gov/consumer-tools/credit-reports-and-scores/credit-discrimination-is-illegal/)), y en la UE el AI Act considera de alto riesgo la IA que evalúa la solvencia de las personas ([AI Act, anexo III](https://ai-act-service-desk.ec.europa.eu/en/ai-act/annex-3)). También unimos `Husband` y `Wife` en `Conyuge`, porque esa variable dejaba ver el sexo. Las guardamos solo para revisar el modelo al final.

---

## Datos

Usamos el dataset **Adult** del UCI Machine Learning Repository: https://archive.ics.uci.edu/dataset/2/adult

Sale del **censo de EE. UU. de 1994** y tiene **32.561 personas** con 14 variables (edad, tipo de empleo, estudios, estado civil, ocupación, raza, sexo, horas trabajadas, país de origen, etc.) y la variable que queremos predecir, `ingresos`.

### Ventajas

- Es público, gratuito y está bien documentado.
- Tiene un tamaño manejable.
- Mezcla variables numéricas y de texto.
- Tiene pocos datos faltantes (menos de un 6 % en las columnas afectadas).

### Desventajas

- **Es de 1994 y solo de EE. UU.**: los sueldos han cambiado mucho. Una alternativa actual es *ACSIncome*, con datos del censo de 2014-2018 ([folktables](https://github.com/socialfoundations/folktables)).
- **Las clases están desbalanceadas:** un 76 % gana 50.000 dólares o menos y solo un 24 % gana más.
- **El fichero viene "sucio":** no tiene cabecera, los textos llevan un espacio delante y los datos faltantes aparecen como `?`.
- **Hay valores tope** (ganancias de 99.999 y edades de 90) y países mal escritos.
- **Tiene variables delicadas** (sexo y raza).

---

## Planteamiento

Es un problema de **aprendizaje supervisado** de **clasificación binaria**: para cada persona queremos predecir si gana más de 50.000 dólares (**1**) o no (**0**).

- **Variable objetivo (y):** `ingresos`.
- **Variables de entrada (X):** `edad`, `educacion_num`, `horas_semana`, `log_ganancia`, `log_perdida`, `tiene_capital`, `tipo_empleo`, `estado_civil`, `ocupacion` y `relacion`.

### Métricas

- **AUC (métrica principal):** mide si el modelo pone por delante a los que ganan más de 50K. Es lo que necesita el banco para ordenar a sus clientes, y no depende del umbral.
- **Coste = (1·FP + 3·FN) / n:** para elegir el umbral.
- **Sensibilidad y precisión:** qué parte de los que ganan más de 50K encontramos, y qué parte de los que seleccionamos gana más de 50K de verdad.
- **Accuracy:** no nos fiamos de ella, porque diciendo siempre que no ya se acierta el 76 %.

---

## Proceso

### 1. EDA (notebook 00)

Es el EDA de la primera entrega, con las correcciones de la profesora añadidas.

- Eliminamos `educacion` (repite `educacion_num`) y `peso_censo` (es un dato interno del censo).
- No borramos duplicados: son personas distintas con un perfil muy común.
- Rellenamos los faltantes con `Desconocido`, porque la gente sin ocupación apuntada gana menos.
- Los atípicos son reales, así que no borramos ninguno.
- Agrupamos los países en `United-States` y `Otro`.
- **Nuevo:** el uso de la predicción, la decisión sobre sexo y raza (apartado 8.1) y el plan de trabajo (apartado 11).

### 2. Separación (notebook 01)

`train_test_split` con un **70 % para train** (22.792 personas) y un **30 % para test** (9.769), estratificado y con `random_state=42`. Los dos conjuntos tienen el mismo 24 % de gente que gana más de 50K. El test solo se usa al final. Para elegir variables y comparar modelos usamos **validación cruzada de 5 folds** dentro del train.

Antes de separar repetimos la limpieza del EDA y unimos `Husband` y `Wife` en `Conyuge`, para que `relacion` no diga el sexo. Son cambios fila a fila, así que no se cuela información del test.

### 3. Variables nuevas y selección (notebook 01)

- **`log_ganancia` y `log_perdida`:** logaritmo de las ganancias y pérdidas de capital, porque tienen valores enormes (hasta 99.999).
- **`tiene_capital`:** vale 1 si la persona tiene ganancias o pérdidas de capital. Solo la tiene un 13 %, pero de ellos un 58 % gana más de 50K, frente al 19 % del resto.
- **Selección:** comparamos con una regresión logística y validación cruzada las variables originales, las nuevas, y las nuevas quitando cada variable de una en una:

| Variables | AUC |
|---|---|
| Originales | 0,9033 |
| **Nuevas** | **0,9054** |
| Sin `educacion_num` | 0,8942 |
| Sin `log_ganancia` | 0,8950 |
| Sin `log_perdida` | 0,8959 |
| Sin `tiene_capital` | 0,8967 |
| Sin `pais_origen` | 0,9053 |

Quitando cualquier variable el AUC baja, menos con `pais_origen`, que quitamos. Las que más aportan son `educacion_num`, `log_ganancia`, `log_perdida` y `tiene_capital`.

### 4. Modelo base y candidatos (notebook 02)

Todos con las variables finales y validación cruzada de 5 folds:

| Modelo | AUC entrenamiento | AUC validación |
|---|---|---|
| **Modelo base: regresión logística** | 0,9066 | **0,9053** |
| Árbol de decisión sin límite | 0,9981 | 0,7710 |
| Naive Bayes | 0,8574 | 0,8564 |

La regresión logística no sobreajusta. El árbol sin límite se aprende el train de memoria y Naive Bayes falla porque las variables no son independientes.

### 5. Hiperparámetros (notebook 02)

Con `GridSearchCV`:
- **Regresión logística:** el mejor es `C = 10`, con un AUC de **0,906**.
- **Árbol:** el mejor (profundidad 12, al menos 50 personas por hoja, criterio `gini`) llega a 0,903.
- **Naive Bayes:** no lo ajustamos, porque queda muy lejos de los otros dos.

**Nos quedamos con la regresión logística con `C = 10`:** tiene el mejor AUC y es la más fácil de explicar.

### 6. Umbral (notebook 02)

El modelo da una probabilidad, y el umbral decide a partir de cuál ofrecemos el producto. Con `cross_val_predict` calculamos el coste de cada umbral sin tocar el test. El mínimo sale en **0,2** (coste 0,269), frente a 0,341 con el umbral por defecto de 0,5.

### 7. Evaluación final (notebook 03)

Entrenamos con todo el train y evaluamos **una sola vez** en el test:

| | AUC | Sensibilidad | Precisión | Accuracy | Coste por persona |
|---|---|---|---|---|---|
| **Modelo final (umbral 0,2)** | **0,911** | **0,898** | **0,535** | 0,788 | **0,262** |
| Modelo final con umbral 0,5 | 0,911 | 0,613 | 0,749 | 0,857 | 0,329 |
| No contactar a nadie | — | 0 | — | — | 0,722 |
| Contactar a todos | — | 1 | — | — | 0,759 |

**Revisión por sexo y raza:** el modelo encuentra al 92 % de los hombres que ganan más de 50K, pero solo al 80 % de las mujeres. Por raza, en los grupos grandes la sensibilidad es parecida (89-90 %).

---

## Conclusiones

- **El modelo funciona y no sobreajusta:** el AUC es casi igual en train (0,907), validación cruzada (0,906) y test (0,911).
- **Le sirve al banco:** encuentra al 90 % de la gente que gana más de 50K y reduce el coste un **64 %** frente a no usar modelo.
- **Lo sencillo funciona mejor:** la regresión logística gana al árbol y a Naive Bayes, y es la más fácil de explicar.
- **Las variables nuevas ayudan**, sobre todo `tiene_capital` y los logaritmos.
- **Quitar sexo y raza no basta:** el modelo encuentra peor a las mujeres con ingresos altos.

**Limitaciones:** los datos son de 1994 y solo de EE. UU.; el coste 3:1 es un supuesto que tendría que confirmar el banco; y el modelo solo prioriza, luego hay que comprobar los ingresos reales.

**Mejoras:** usar datos actuales, probar otros modelos (por ejemplo, Random Forest) y reducir la diferencia entre hombres y mujeres.

---

## Fuentes

- Becker, B. y Kohavi, R. (1996). *Adult*. UCI Machine Learning Repository. https://archive.ics.uci.edu/dataset/2/adult
- Ding, F. et al. (2021). *Retiring Adult: New Datasets for Fair Machine Learning*. NeurIPS. https://github.com/socialfoundations/folktables
- CFPB. *Credit discrimination is illegal*. https://www.consumerfinance.gov/consumer-tools/credit-reports-and-scores/credit-discrimination-is-illegal/
- Comisión Europea. *AI Act, Annex III*. https://ai-act-service-desk.ec.europa.eu/en/ai-act/annex-3
- Experian. *Income Insight*. https://www.experian.com/consumer-information/income-insight
