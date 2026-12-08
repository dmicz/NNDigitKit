#include <stdio.h>
#include <math.h>
#include <stdlib.h>
#include <time.h>
#include <string.h>
#include <stdbool.h>

#define CIMGUI_DEFINE_ENUMS_AND_STRUCTS
#define CIMGUI_USE_GLFW
#define CIMGUI_USE_OPENGL3
#include <cimgui/cimgui.h>
#include <cimgui/cimgui_impl.h>

#define GLFW_INCLUDE_NONE
#include <glad/gl.h>
#include <GLFW/glfw3.h>

/* multilayer_perceptron.h first: the headers include each other, and GCC/Clang
 * reject sgd()'s prototype if util/file.h comes first */
#include "multilayer_perceptron.h"
#include "util/math_utils.h"
#include "util/file.h"
#include "linalg/vector.h"
#include "linalg/matrix.h"
#include "fast/nn.h"

/* Train with the fast engine (fast/): same math, same seed behaviour, same
 * output file as the original sgd() path. */
static void train_fast(const char* backend, int threads, int layer_count, const int* layer_sizes, int seed,
	int minibatch_size, int epochs, float learning_rate, int eval_each_epoch) {
	nn_model model;
	if (!nn_model_create(&model, layer_count, layer_sizes)) return;
	srand(seed);
	nn_model_init_like_original(&model);

	printf("Loading training data...\n");
	nn_dataset train, test;
	if (!nn_dataset_load(&train, "mnist/train-images.idx3-ubyte", "mnist/train-labels.idx1-ubyte") ||
		!nn_dataset_load(&test, "mnist/t10k-images.idx3-ubyte", "mnist/t10k-labels.idx1-ubyte")) {
		nn_model_free(&model);
		return;
	}
	nn_train_config cfg = { backend, threads, minibatch_size, epochs, learning_rate, 1 };
	nn_trainer* t = nn_trainer_create(&model, &train, &test, &cfg);
	if (t) {
		printf("[ ==== TRAINING (%s, %d thread%s) ==== ]\n", backend, threads, threads == 1 ? "" : "s");
		double total = 0.0;
		for (int epoch = 0; epoch < epochs; epoch++) {
			double t0 = nn_now();
			nn_trainer_epoch(t);
			nn_trainer_sync(t);
			double dt = nn_now() - t0;
			total += dt;
			if (eval_each_epoch || epoch == epochs - 1) {
				nn_eval_result r = nn_trainer_evaluate(t);
				printf("Correct: %d/%d\tAccuracy: %f\tCost: %f\tEpoch: %d/%d\t(%.3f s)\n", r.correct, test.count,
					(float)r.correct / test.count, r.cost, epoch + 1, epochs, dt);
			}
			else {
				printf("Epoch: %d/%d\t(%.3f s)\n", epoch + 1, epochs, dt);
			}
		}
		nn_trainer_sync(t);
		printf("[ ==== TRAINING COMPLETE: %.2f s ==== ]\n", total);
		nn_model_save(&model, "multilayer-perceptron.bin");
		nn_trainer_free(t);
	}
	nn_dataset_free(&train);
	nn_dataset_free(&test);
	nn_model_free(&model);
}

void glfw_error_callback(int error, const char* description)
{
	fprintf(stderr, "Error: %s\n", description);
}

static void glfw_key_callback(GLFWwindow* window, int key, int scancode, int action, int mods) {
	if (key == GLFW_KEY_ESCAPE && action == GLFW_PRESS) {
		glfwSetWindowShouldClose(window, GLFW_TRUE);
	}
}


int main(int argc, char* argv[]) {
	glfwSetErrorCallback(glfw_error_callback);
	if (!glfwInit()) {
		return 1;
	}

	glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
	glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
	GLFWwindow* window = glfwCreateWindow(480, 480, "NNDigitKit", NULL, NULL);
	if (!window)
	{
		printf("GLFW could not create window");
		return 1;
	}
	glfwSetKeyCallback(window, glfw_key_callback);

	glfwMakeContextCurrent(window);
	gladLoadGL(glfwGetProcAddress);
	glfwSwapInterval(1);

	struct ImGuiContext* ctx = igCreateContext(NULL);
	struct ImGuiIO* io = igGetIO();
	ImGui_ImplGlfw_InitForOpenGL(window, true);
	ImGui_ImplOpenGL3_Init("#version 330 core");

	igStyleColorsDark(NULL);

	int width, height;

	int seed = 1698931523;

	const int MAX_LAYER_COUNT = 6;
	const int MAX_LAYER_SIZE = 1000;
	int* layer_sizes = calloc(MAX_LAYER_COUNT, sizeof(int));
	layer_sizes[0] = 784;
	layer_sizes[1] = 30;
	layer_sizes[2] = 10;
	int layer_count = 3;

	int minibatch_size = 10, epochs = 30;
	float learning_rate = 3.0;

	/* compute backends: the original code first, then every fast-engine
	 * kernel set this CPU supports */
	const char* backend_names[20];
	int backend_count = 0, backend_choice = 0;
	backend_names[backend_count++] = "original";
	{
		int n;
		const nn_kernels* const* all = nn_all_kernels(&n);
		for (int i = 0; i < n && backend_count < 18; i++)
			if (!all[i]->available || all[i]->available()) backend_names[backend_count++] = all[i]->name;
#ifdef NN_HAVE_CUDA
		backend_names[backend_count++] = "cuda";
#endif
		static const char* preferred[] = { "avx512", "neon", "avx2", "autovec" };
		for (int p = 0; p < 4 && backend_choice == 0; p++)
			for (int i = 1; i < backend_count; i++)
				if (strcmp(backend_names[i], preferred[p]) == 0) backend_choice = i;
	}
	int threads = 1;
	bool eval_each_epoch = true;
	const int max_threads = nn_cpu_count();

	while (!glfwWindowShouldClose(window)) {
		glfwPollEvents();

		ImGui_ImplOpenGL3_NewFrame();
		ImGui_ImplGlfw_NewFrame();
		igNewFrame();

		const ImGuiViewport* viewport = igGetMainViewport();
		igSetNextWindowPos(viewport->WorkPos, 0, (struct ImVec2) { 0, 0 });
		igSetNextWindowSize(viewport->WorkSize, 0);

		igBegin("NNDigitKit Config", NULL, ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoSavedSettings);
		igTextColored((struct ImVec4) { 0, 0, 255, 255 }, "NNDigitKit Config");
		
		igText("Random seeding");
		igInputInt("Seed", &seed, NULL, NULL, NULL);
		if (igButton("Use time()", (struct ImVec2) { 0, 0 })) {
			seed = time(NULL);
		}
		igSeparator();

		igText("Layer Settings");

		if (igSliderInt("Layer count", &layer_count, 2, 6, NULL, ImGuiSliderFlags_None)) {
			layer_sizes[layer_count - 1] = 10;
		}

		igSeparator();

		for (int i = 0; i < layer_count; i++) {
			char label[13];
			if (i == 0) {
				igPushStyleColor_U32(ImGuiCol_FrameBg, 0xAA3a2817);
				snprintf(label, sizeof(label), "Input Layer");
			}
			else if (i == layer_count - 1) {
				igPushStyleColor_U32(ImGuiCol_FrameBg, 0xAA3a2817);
				snprintf(label, sizeof(label), "Output Layer");
			}
			else {
				igPushStyleColor_U32(ImGuiCol_FrameBg, 0xFF482E1D);
				snprintf(label, sizeof(label), "Layer %d", i + 1);
			}

			if (igInputInt(label, &layer_sizes[i], NULL, NULL, ((i == 0 || i == layer_count - 1) ? ImGuiInputTextFlags_ReadOnly : ImGuiInputTextFlags_None))) {
				if (layer_sizes[i] < 1) layer_sizes[i] = 1;
				else if (layer_sizes[i] > MAX_LAYER_SIZE) layer_sizes[i] = MAX_LAYER_SIZE;
			}
			igPopStyleColor(1);
		}

		igSeparator();

		igText("Hyperparameters");
		if (igInputInt("Mini-batch Size", &minibatch_size, NULL, NULL, ImGuiInputTextFlags_None)) {
			if (minibatch_size < 1) minibatch_size = 1;
			else if (minibatch_size > 60000) minibatch_size = 60000;
		}
		if (igInputInt("Epochs", &epochs, NULL, NULL, ImGuiInputTextFlags_None)) {
			if (epochs < 1) epochs = 1;
			else if (epochs > 100) epochs = 100;
		}
		
		if (igInputFloat("Learning Rate", &learning_rate, 0.0f, 0.0f, "%.2f", ImGuiInputTextFlags_None)) {
			if (learning_rate < 0.0f) learning_rate = 0.0f;
		}


		igSeparator();
		igText("Compute backend");
		igCombo_Str_arr("Backend", &backend_choice, backend_names, backend_count, 10);
		if (backend_choice != 0) {
			igSliderInt("Threads", &threads, 1, max_threads, NULL, ImGuiSliderFlags_None);
			igCheckbox("Evaluate every epoch", &eval_each_epoch);
		}
		igSeparator();

		igPushStyleColor_U32(ImGuiCol_Button, 0xCC0000FF);
		igPushStyleColor_U32(ImGuiCol_ButtonHovered, 0xAA0000FF);
		igPushStyleColor_U32(ImGuiCol_ButtonActive, 0x663333FF);
		if (igButton("Start SGD", (struct ImVec2) { 0, 0 })) {
			glfwSetWindowShouldClose(window, true);
		}
		igPopStyleColor(3);
		igEnd();

		// igShowDemoWindow(NULL);

		glfwGetFramebufferSize(window, &width, &height);
		glViewport(0, 0, width, height);
		glClear(GL_COLOR_BUFFER_BIT);
		glClearColor(0.0, 0.0, 0.0, 0.0);

		igRender();
		ImGui_ImplOpenGL3_RenderDrawData(igGetDrawData());



		glfwSwapBuffers(window);
	}
	glfwDestroyWindow(window);

	if (backend_choice != 0) {
		train_fast(backend_names[backend_choice], threads, layer_count, layer_sizes, seed, minibatch_size, epochs,
			learning_rate, eval_each_epoch);
		free(layer_sizes);
		ImGui_ImplOpenGL3_Shutdown();
		ImGui_ImplGlfw_Shutdown();
		glfwTerminate();
		return 0;
	}

	struct MultilayerPerceptron neural_network = multilayerperceptron_create(layer_count, layer_sizes);
	srand(seed);

	printf("Loading training data...\n");

	struct LabeledData training_data = read_labeled_image_files("mnist/train-images.idx3-ubyte", "mnist/train-labels.idx1-ubyte");
	struct LabeledData testing_data = read_labeled_image_files("mnist/t10k-images.idx3-ubyte", "mnist/t10k-labels.idx1-ubyte");

	for (int i = 0; i < layer_count - 1; i++) {
		vector_apply_unary_operation(neural_network.biases[i], &func_std_norm_dist);
		matrix_random_init(&neural_network.weights[i]);
	}
	printf("[ ==== TRAINING ==== ]\n");

	sgd(neural_network, training_data, testing_data, minibatch_size, epochs, learning_rate);

	printf("[ ==== TRAINING COMPLETE ==== ]\n");
	save_multilayerperceptron(neural_network);
	
	multilayerperceptron_free(&neural_network);

	free_labeled_data(training_data);
	free_labeled_data(testing_data);


	ImGui_ImplOpenGL3_Shutdown();
	ImGui_ImplGlfw_Shutdown();
	glfwTerminate();
	return 0;
}