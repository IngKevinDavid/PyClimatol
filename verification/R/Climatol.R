#***************************************************************#
#      COMPLETACION DE SERIES DE TIEMPO MEDIANTE CLIMATOL       #
#            Método de imputación espacio temporal              #
#--Autor: Ing. Kevin David Condori Quispe, Wtsp:+591 75148380---#
#----------------CORREO: kevincondori98@gmail.com---------------#

verification_dir <- "D:/Rstudio/01_proyectos/pyclimatol/verification/R"

# Instalar y cargar paquetes necesarios
clc <- function() cat("\014")
clc()
if (length(dev.list()) > 0) dev.off()

ipak <- function(pkg){
  new.pkg <- pkg[!(pkg %in% installed.packages()[, "Package"])]
  if (length(new.pkg)) {
    install.packages(new.pkg, dependencies = TRUE)
  }
  sapply(pkg, require, character.only = TRUE)
}

# Usage
packages <- c("climatol", "maps", "mapdata", "readxl", "tidyverse", "lubridate",
              "dplyr", "tidyr", "sp", "gstat", "raster", "ncdf4", "devtools", "terra",
              "Rcpp","glue")
ipak(packages)

# Ubicamos la carpeta donde se encuentra la información Climática
setwd(verification_dir)

#Definir años de estudio
anyi <- as.Date('1961-01-01') #Año inicial de analisis
anyf <- as.Date('2005-12-31') #Año final de analisis

# ==== Ordenar información en formato climatol para Temperaturas Max ====

homogen('Temp',anyi = year(anyi), anyf = year(anyf), expl = TRUE)

# Ajuste de homogeneizacion mensual
homogen("Temp", anyi = year(anyi), anyf = year(anyf),
        inht = 30)

# Obtención de los resultados homogeneizados
load(glue("Temp_{year(anyi)}-{year(anyf)}.rda"))

# Revisamos los resultados de la información
dahstat("Temp", year(anyi), year(anyf), stat = "series")
