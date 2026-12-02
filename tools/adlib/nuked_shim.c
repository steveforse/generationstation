#include <stdlib.h>
#include "nukedopl3.h"
void *opl_new(unsigned rate) { opl3_chip *c = calloc(1, sizeof(opl3_chip)); OPL3_Reset(c, rate); return c; }
void opl_write(void *c, unsigned reg, unsigned char v) { OPL3_WriteReg((opl3_chip *)c, (uint16_t)reg, v); }
void opl_render(void *c, short *out, unsigned frames) { OPL3_GenerateStream((opl3_chip *)c, out, frames); }
void opl_free(void *c) { free(c); }
