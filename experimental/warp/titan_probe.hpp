// Isolate all thirty QKV/gate matrices on the same first-layer activation.
extern "C" int titan_probe(FourState *s, const FourModel *model, const int *ids,
                           int n, float *ms, float *first) {
  if (!s || !model || !ids || !ms || !first || n < 1 ||
      (n > 6 && n != 8 && n != 16))
    return -1;
  auto m = &s->m;
  auto f = &s->f;
  Inputs inputs{};
  for (int i = 0; i < n; i++) {
    if (ids[i] < 0 || ids[i] >= Vocab)
      return -1;
    inputs.token[i] = ids[i];
  }
  embed<<<dim3(8, n), 256>>>(model->embedding, inputs, m->x);
  // Only x matters here. Initialize raw before setup4's side computation.
  if (hipMemsetAsync(f->raw, 0, n * 1152) != hipSuccess)
    return -2;
  setup4<<<dim3(8, n), 256>>>(f, m->x);
  mix4(f, model->layers[0].attn, m->a, n);
  auto project_layer = [&](int i) {
    auto l = model->layers[i].l;
    if (l.z.kind == 308)
      titan_run<false>(m, l.z, n);
    else if (l.z.kind == 316)
      titan_run<true>(m, l.z, n);
    else
      project(l.qkv, m->a, m->columns, n);
  };
  hipEvent_t a, b;
  if (hipEventCreate(&a) != hipSuccess)
    return -3;
  if (hipEventCreate(&b) != hipSuccess) {
    (void)hipEventDestroy(a);
    return -3;
  }
  auto run = [&]() {
    if (hipEventRecord(a) != hipSuccess)
      return -4;
    for (int i = 0; i < 40; i++)
      if (i % 4 != 3)
        project_layer(i);
    if (hipEventRecord(b) != hipSuccess ||
        hipEventSynchronize(b) != hipSuccess ||
        hipEventElapsedTime(ms, a, b) != hipSuccess)
      return -5;
    project_layer(0);
    return hipGetLastError() == hipSuccess &&
                   hipMemcpy(first, m->columns, n * 12288 * sizeof(float),
                             hipMemcpyDeviceToHost) == hipSuccess
               ? 0
               : -6;
  };
  int rc = run();
  (void)hipEventDestroy(b);
  (void)hipEventDestroy(a);
  return rc;
}
