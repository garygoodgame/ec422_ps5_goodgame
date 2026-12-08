library(tidyverse)
library(fpp3)
library(glmnet)
library(ranger)
library(xgboost)
library(fredr)
library(pROC)


## Part 2

fm <- read_csv("data/fredmd_transformed.csv", show_col_types = FALSE)
dim(fm)

fm_u <- fm |>
  mutate(y_next = lead(UNRATE)) |>     # next month's change in the unemployment rate
  filter(!is.na(y_next))

X <- fm_u |> select(-date, -y_next) |> as.matrix()   # predictors: all series this month
y <- fm_u$y_next                                     # target: next month's change

train <- fm_u$date < as.Date("1979-12-01")                                     # 1960-1979
val   <- fm_u$date >= as.Date("1979-12-01") & fm_u$date < as.Date("1989-12-01") # 1980-1989

X_train <- X[train, ]
y_train <- y[train]
X_val   <- X[val, ]
y_val   <- y[val]

mean(y_train)
mean(y_val)
# Both means are close to zero, however the mean of y_train is positive and the mean of y_val is negative. This indicates that the unemployment rate was increasing on average during the training period and decreasing on average during the validation period.

## 2.2 

grid <- 10^seq(2, -3, length.out = 60)

fit_lasso <- glmnet(X_train, y_train, alpha = 1, lambda = grid)
fit_ridge <- glmnet(X_train, y_train, alpha = 0, lambda = grid)

validation <- bind_rows(
  tibble(method = "Lasso", lambda = grid,
         rmse = sqrt(colMeans((y_val - predict(fit_lasso, X_val))^2))),
  tibble(method = "Ridge", lambda = grid,
         rmse = sqrt(colMeans((y_val - predict(fit_ridge, X_val))^2))))

ggplot(validation, aes(lambda, rmse, color = method)) +
  geom_line() +
  scale_x_log10() +
  labs(title = "Validation RMSE, 1980-1989",
       x = "lambda (log scale)", y = "RMSE", color = NULL) +
  theme_minimal()

lam_lasso <- grid[which.min(validation$rmse[validation$method == "Lasso"])]
lam_ridge <- grid[which.min(validation$rmse[validation$method == "Ridge"])]
c(lasso = lam_lasso, ridge = lam_ridge)

# For lasso, the chosen lambda is 0.0126, and for ridge the chosen lambda is 0.2863.
# For both lasso and ridge, the validation RMSE is highest at the lowest and highest values of lambda. 
# At a very small lambda, both models are basically identical to standard OLS. At our highest value of lambda, the models perform poorly for differnt reasons. 
# Lambda close to one for lasso means every predictor is shrunk to zero, and for ridge it retains every feature but shrinks them all to near zero.

## 2.3

first <- fm_u$date < as.Date("1989-12-01")
b <- coef(glmnet(X[first, ], y[first], alpha = 1, lambda = grid), s = lam_lasso)

kept <- tibble(series = rownames(b), beta = b[, 1]) |>
  filter(series != "(Intercept)", beta != 0) |>
  arrange(desc(abs(beta)))

kept
nrow(kept)

# Lasso keeps 19 of the 121 series.
# the top four series all have negative coefficients while the fifth has a positive coefficient.
# The signs of the parameters all make sense. UNRATE is not among the top five.

## 2.4

origins <- which(fm_u$date >= as.Date("1989-12-01"))
own <- X[, "UNRATE"]           # this month's change in unemployment, for the AR(1)

e_ar <- e_ridge <- e_lasso <- n_kept <- numeric(length(origins))
for (j in seq_along(origins)) {
  T <- origins[j]
  tr <- 1:(T - 1)               # rows in this training sample
  e_ar[j] <- y[T] - sum(coef(lm(y[tr] ~ own[tr])) * c(1, own[T]))
  f_r <- glmnet(X[tr, ], y[tr], alpha = 0, lambda = grid)
  f_l <- glmnet(X[tr, ], y[tr], alpha = 1, lambda = grid)
  e_ridge[j] <- y[T] - predict(f_r, X[T, ], s = lam_ridge)
  e_lasso[j] <- y[T] - predict(f_l, X[T, ], s = lam_lasso)
  n_kept[j] <- sum(coef(f_l, s = lam_lasso)[-1] != 0)
}

unrate_results <- tibble(
  Model = c("AR(1)", "Ridge", "Lasso"),
  RMSE = sqrt(c(mean(e_ar^2), mean(e_ridge^2), mean(e_lasso^2))),
  MAE = c(mean(abs(e_ar)), mean(abs(e_ridge)), mean(abs(e_lasso))))
unrate_results

saveRDS(list(table = unrate_results, e_ar = e_ar, e_ridge = e_ridge,
             e_lasso = e_lasso, n_kept = n_kept, origins = origins),
        "results/unrate_race.rds")

# There are 420 forecasts in this horse race, which is the number of months from December 1989 to March 2025.
# The lasso model performed best with a RMSE of 0.136. The AR1 model performed worst with an RMSE of 0.152. In percent terms, the lasso model is 10.5% better than the AR1 model.

forecast::dm.test(e_ar, e_lasso, h = 1, power = 2)

# Our p-value is significantly smaller than 0.05, so we reject the null hypothesis that the two models have equal accuracy. 
# Our DM stat is 3.8003 which tells us that the lasso model is significantly more accurate than the AR1 model.

tibble(date = fm_u$date[origins], n_kept = n_kept) |>
  ggplot(aes(date, n_kept)) +
  geom_line() +
  labs(title = "Number of series kept by the lasso",
       x = "Forecast origin", y = "Series kept") +
  theme_minimal()

# Looking at the graph, it seems like lasso's number of series kept is somewhat all over the place. It starts flat, then has a spike around 1997 and then decreases over time.

## 2.5

penalized_race <- function(target) {
  d <- fm |> mutate(y_next = lead(.data[[target]])) |> filter(!is.na(y_next))
  X <- d |> select(-date, -y_next) |> as.matrix()
  y <- d$y_next
  own <- X[, target]
  train <- d$date < as.Date("1979-12-01")
  val   <- d$date >= as.Date("1979-12-01") & d$date < as.Date("1989-12-01")
  lam <- c(ridge = 0, lasso = 1) |>            # choose lambda on the validation sample
    map_dbl(function(a) {
      f <- glmnet(X[train, ], y[train], alpha = a, lambda = grid)
      grid[which.min(colMeans((y[val] - predict(f, X[val, ]))^2))]
    })
  origins <- which(d$date >= as.Date("1989-12-01"))
  e_ar <- e_ridge <- e_lasso <- numeric(length(origins))
  for (j in seq_along(origins)) {
    T <- origins[j]
    tr <- 1:(T - 1)
    e_ar[j] <- y[T] - sum(coef(lm(y[tr] ~ own[tr])) * c(1, own[T]))
    f_r <- glmnet(X[tr, ], y[tr], alpha = 0, lambda = grid)
    f_l <- glmnet(X[tr, ], y[tr], alpha = 1, lambda = grid)
    e_ridge[j] <- y[T] - predict(f_r, X[T, ], s = lam["ridge"])
    e_lasso[j] <- y[T] - predict(f_l, X[T, ], s = lam["lasso"])
  }
  tibble(target,
         RMSE_AR = sqrt(mean(e_ar^2)),
         RMSE_ridge = sqrt(mean(e_ridge^2)),
         RMSE_lasso = sqrt(mean(e_lasso^2)))
}

penalized_race("UNRATE")    # should match your results in 2.4
penalized_race("HOUST")

# For HOUST, the lasso performed best with RMSE of 0.0761 and ridge did the worst with RMSE of 0.102. 
# Lasso does much better than ridge because housing starts is a sparse problem: this month's value is by far the most important predictor. Ridge shrinks that parameter and spreads weight across many less useful series, while lasso can drop those and keep a large parameter on current housing starts.

## Part 3

elec <- vic_elec |>
  index_by(Date = as_date(Time)) |>
  summarise(Peak = max(Demand) / 1e3,          # peak half-hourly demand (GW)
            Temp = max(Temperature),           # daily max temperature (C)
            Holiday = any(Holiday)) |>
  mutate(Day = wday(Date, label = TRUE),       # day of the week
         Lag1 = lag(Peak, 1),                  # yesterday's peak
         Lag7 = lag(Peak, 7),                  # peak one week ago
         TempLag1 = lag(Temp, 1)) |>           # yesterday's max temperature
  filter(!is.na(Lag7)) |>
  as_tibble()

ggplot(elec, aes(x = Temp, y = Peak)) +
  geom_point(alpha = 0.4) +
  labs(title = "Daily peak electricity demand vs. maximum temperature",
       x = "Daily maximum temperature (°C)",
       y = "Peak demand (GW)") +
  theme_minimal()

# The graph is somewhat v-shaped which makes sense. The trough of the v is roughly at 22c which makes sense. Most people are comfortable at that temperature and use more electricity when the daily peak goes above or below.

# 3.2

features <- c("Day", "Holiday", "Temp", "Lag1", "Lag7")

fit_xgb <- function(d, depth, eta, rounds) {
  xgboost(x = d[features], y = d$Peak, nrounds = rounds, max_depth = depth,
          learning_rate = eta, nthreads = 1, seed = 422)
}

tr <- filter(elec, year(Date) == 2012)
va <- filter(elec, year(Date) == 2013)

xgb_grid <- expand_grid(depth = c(2, 4, 6), eta = c(0.05, 0.3), rounds = c(100, 500))
xgb_grid$val_rmse <- NA
for (i in 1:nrow(xgb_grid)) {
  m <- fit_xgb(tr, xgb_grid$depth[i], xgb_grid$eta[i], xgb_grid$rounds[i])
  xgb_grid$val_rmse[i] <- sqrt(mean((va$Peak - predict(m, va[features]))^2))
}
xgb_grid <- arrange(xgb_grid, val_rmse)
xgb_grid
best <- xgb_grid[1, ]

# The code tries 12 combinations of tuning parameters. The chosen model has depth 2, a learning rate of 0.3, and 100 trees, with a validation RMSE of 0.315 GW. Deeper trees generally do worse than shallow ones, likely because they overfit the 2012 training data, which is only one year of daily observations.

# 3.3

test_dates <- elec$Date[year(elec$Date) == 2014]
refit_dates <- test_dates[seq(1, length(test_dates), by = 28)]

elec_fc <- NULL
for (k in seq_along(refit_dates)) {
  start <- refit_dates[k]
  end <- if (k < length(refit_dates)) refit_dates[k + 1] - 1 else max(elec$Date)
  train <- filter(elec, Date < start)
  test <- filter(elec, Date >= start, Date <= end)
  m_lin  <- lm(Peak ~ Day + Holiday + Temp + Lag1 + Lag7, data = train)
  m_quad <- lm(Peak ~ Day + Holiday + Temp + I(Temp^2) + Lag1 + Lag7, data = train)
  m_rf   <- ranger(Peak ~ Day + Holiday + Temp + Lag1 + Lag7, data = train, seed = 422)
  m_xgb  <- fit_xgb(train, best$depth, best$eta, best$rounds)
  elec_fc <- bind_rows(elec_fc, tibble(
    Date = test$Date, Actual = test$Peak,
    srw = test$Lag7,
    linear = predict(m_lin, test),
    quadratic = predict(m_quad, test),
    forest = predict(m_rf, test)$predictions,
    boosting = predict(m_xgb, test[features])))
}

elec_accuracy <- function(fc) {
  fc |>
    pivot_longer(-c(Date, Actual), names_to = "Model", values_to = "Forecast") |>
    group_by(Model) |>
    summarise(RMSE = sqrt(mean((Actual - Forecast)^2)),
              MAE = mean(abs(Actual - Forecast))) |>
    arrange(RMSE)
}
elec_accuracy(elec_fc)

saveRDS(elec_fc, "results/elec_fc.rds")

# Boosting has the lowest RMSE and MAE. 

max(elec$Peak[year(elec$Date) <= 2013])
elec_fc |> filter(Actual > max(elec$Peak[year(elec$Date) <= 2013]))

#The 2012–2013 maximum peak was 8.90 GW, and five days in January 2014 exceeded it. The forest and boosting under-forecast all five. This is because trees predict from averages of training observations, so they cannot extrapolate well beyond what they have seen. The quadratic regression can, and it forecast at or above the actual peak on all five days, although it overshot by about 1.5 GW on January 16 and 17. This matters to a grid operator because under-forecasting a record peak could leave too little generating capacity and cause blackouts.

# 3.4 

features2 <- c(features, "TempLag1")       # add yesterday's temperature

elec_fc2 <- NULL
for (k in seq_along(refit_dates)) {
  start <- refit_dates[k]
  end <- if (k < length(refit_dates)) refit_dates[k + 1] - 1 else max(elec$Date)
  train <- filter(elec, Date < start)
  test <- filter(elec, Date >= start, Date <= end)
  m_quad2 <- lm(Peak ~ Day + Holiday + Temp + I(Temp^2) + TempLag1 + I(TempLag1^2) +
                  Lag1 + Lag7, data = train)
  m_xgb2 <- xgboost(x = train[features2], y = train$Peak, nrounds = best$rounds,
                    max_depth = best$depth, learning_rate = best$eta,
                    nthreads = 1, seed = 422)
  elec_fc2 <- bind_rows(elec_fc2, tibble(
    Date = test$Date, Actual = test$Peak,
    quadratic_templag = predict(m_quad2, test),
    boosting_templag = predict(m_xgb2, test[features2])))
}
elec_accuracy(elec_fc2)

# Adding yesterday's temperature lowers the quadratic regression's RMSE from 0.337 to 0.272 GW and boosting's from 0.318 to 0.300 GW. The quadratic regression with lagged temperature is now the best model overall, even though boosting was better before. This suggests that building better features can matter more than choosing a fancier model. A simple regression with the right information beat a more complex machine learning method.

## Part 4

ids <- c("USREC", "GS10", "TB3MS", "UNRATE")
rec_raw <- map(ids, \(id) fredr(series_id = id) |>
                 select(date, value) |>
                 rename(!!id := value)) |>
  reduce(inner_join, by = "date")
write_csv(rec_raw, "data/recession_data.csv")

rec_raw <- read_csv("data/recession_data.csv", show_col_types = FALSE)

rec_race <- function(h) {
  d <- rec_raw |>
    mutate(term = GS10 - TB3MS,                    # term spread
           dunemp = UNRATE - lag(UNRATE, 3),       # 3-month change in unemployment
           rec_h = lead(USREC, h)) |>              # recession h months later
    filter(date >= as.Date("1954-01-01"),
           date <= as.Date("2024-12-01") - months(h))
  first <- which(d$date == as.Date("1979-12-01"))
  out <- NULL
  for (o in first:nrow(d)) {
    train <- d[1:(o - h), ]                        # outcomes known by month o
    m_term <- glm(rec_h ~ term, family = binomial, data = train)
    m_unemp <- glm(rec_h ~ dunemp, family = binomial, data = train)
    m_both <- glm(rec_h ~ term + dunemp, family = binomial, data = train)
    m_rf <- ranger(factor(rec_h) ~ term + dunemp, data = train,
                   probability = TRUE, num.trees = 500)
    out <- bind_rows(out, tibble(
      origin = d$date[o],
      target = d$date[o] + months(h),
      y = d$rec_h[o],
      bench = mean(train$rec_h),
      logit_term = predict(m_term, d[o, ], type = "response"),
      logit_unemp = predict(m_unemp, d[o, ], type = "response"),
      logit_both = predict(m_both, d[o, ], type = "response"),
      forest = predict(m_rf, d[o, ])$predictions[, "1"]))
  }
  out
}

set.seed(422)
rec_fc_3 <- rec_race(3)
set.seed(422)
rec_fc_12 <- rec_race(12)
saveRDS(rec_fc_3, "results/rec_fc_3.rds")
saveRDS(rec_fc_12, "results/rec_fc_12.rds")

#4.3

score <- function(fc) {
  fc |>
    pivot_longer(bench:forest, names_to = "Model", values_to = "p") |>
    group_by(Model) |>
    summarise(Brier = mean((y - p)^2),
              AUC = as.numeric(auc(y, p, quiet = TRUE)))
}
score(rec_fc_3)
score(rec_fc_12)

# At h = 3, the 3-month change in unemployment works best, with the lowest Brier score (0.0819) and highest AUC (0.884). At h = 12, the term spread works best, with a Brier score of 0.0843 and an AUC of 0.815.
# Unemployment is a better predictor of a recession in the near term because it shows what is happening currently. The term spread shows expectations about the future that take a while to influence the economy.

# The random forest model does worse than the best logit at either horizon. The forest can end up fitting the quirks of past recessions, while the simpler logit is less prone to overfitting.

rec_raw |>
  filter(date >= as.Date("1954-01-01"), date <= as.Date("2024-12-01")) |>
  summarise(recessions_started = sum(diff(USREC) == 1))

# 4.4
rec_fc_3 |>
  ggplot(aes(target)) +
  geom_area(aes(y = y), fill = "grey85") +
  geom_line(aes(y = logit_unemp), color = "#D55E00") +
  labs(title = "Probability of Recession in Three Months, Logit with Unemployment Change",
       x = "Month being forecast", y = "Probability") +
  theme_minimal()

# The forecast does not give a warning before a recession. It looks like it usually rises once a recession is already underway. This limits its usefulness for a policymaker trying to prevent recessions, since by the time the warning appears it is too late to act.

roc_3 <- roc(rec_fc_3$y, rec_fc_3$logit_unemp, quiet = TRUE)
plot(roc_3, legacy.axes = TRUE)

rec_fc_3 |>
  mutate(bin = cut(logit_unemp, c(0, 0.1, 0.2, 0.4, 1))) |>
  group_by(bin) |>
  summarise(months = n(),
            avg_forecast = mean(logit_unemp),
            share_recession = mean(y))

# The forecasts are only partly well calibrated. The 0.1–0.2 group is close, with an average forecast of 13.4% and recessions in 11.8% of months. The forecasts are too high in the 0–0.1 group (6.9% forecast vs. 0.4% actual) and in the 0.4–1 group (60.9% vs. 41.7%). They are too low in the 0.2–0.4 group (27.8% vs. 44.7%).

rec_fc_3 |>
  summarise(TPR = mean(logit_unemp[y == 1] > 0.25),
            FPR = mean(logit_unemp[y == 0] > 0.25))
# A TPR of 0.491 means that the model correctly identifies 49.1% of the months that are in a recession. A FPR of 0.0582 means that the model incorrectly identifies 5.82% of the months that are not in a recession as being in a recession. 
# The model is better at identifying recessions than non recessions.
# The manufacturer should lower the threshold if missing a recession is more costly than a false alarm

















