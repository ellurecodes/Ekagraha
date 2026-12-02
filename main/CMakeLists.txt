idf_component_register(SRCS "main.cpp" "dsp_stft.cpp" "nn_inference.cpp" INCLUDE_DIRS "." PRIV_REQUIRES esp_driver_i2s esp_driver_gpio esp_timer esp_ringbuf)

set_source_files_properties(nn_inference.cpp dsp_stft.cpp PROPERTIES COMPILE_OPTIONS "-O3;-ffast-math;-funroll-loops")
