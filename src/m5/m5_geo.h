#pragma once
#include "osmos/err.h"
#include "osmos/m5/weights.h"
#include "osmos/model/gguf.h"

/* parse and validate Mistral 5 (general.architecture = "mistral5") metadata into g */
bool m5_geo_read(const Gguf *model, M5Geometry *g, char err[OSMOS_ERR]);
