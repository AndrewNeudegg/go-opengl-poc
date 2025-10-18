package main

import (
	"bufio"
	"fmt"
	"image"
	"image/color"
	"image/draw"
	"log"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"time"

	"github.com/go-gl/gl/v4.1-core/gl"
	"github.com/go-gl/glfw/v3.3/glfw"
	"github.com/go-gl/mathgl/mgl32"
	"golang.org/x/image/font"
	"golang.org/x/image/font/basicfont"
	"golang.org/x/image/math/fixed"
)

const (
	windowWidth       = 800
	windowHeight      = 600
	windowTitle       = "Golang Game Engine - Triangle"
	textMargin        = 12.0
	cameraSpeed       = 3.0
	mouseSensitivity  = 0.1
	scrollSensitivity = 1.5
	minFOV            = 15.0
	maxFOV            = 75.0
	minimapSize       = 180
	minimapMargin     = 16
	minimapHeight     = 25.0
	minimapRange      = 15.0
	consoleMaxLog     = 20
	consoleFontScale  = 1.0
	maxPointLights    = 4
)

var (
	pyramidVertices = []float32{
		// Front face
		0.0, 0.5, 0.0, 0.0, 0.4472136, 0.8944272, 1.0, 0.0, 0.0,
		-0.5, -0.5, 0.5, 0.0, 0.4472136, 0.8944272, 0.0, 1.0, 0.0,
		0.5, -0.5, 0.5, 0.0, 0.4472136, 0.8944272, 0.0, 0.0, 1.0,
		// Right face
		0.0, 0.5, 0.0, 0.8944272, 0.4472136, 0.0, 1.0, 0.0, 0.0,
		0.5, -0.5, 0.5, 0.8944272, 0.4472136, 0.0, 0.0, 0.0, 1.0,
		0.5, -0.5, -0.5, 0.8944272, 0.4472136, 0.0, 1.0, 1.0, 0.0,
		// Back face
		0.0, 0.5, 0.0, 0.0, 0.4472136, -0.8944272, 1.0, 0.0, 0.0,
		0.5, -0.5, -0.5, 0.0, 0.4472136, -0.8944272, 1.0, 1.0, 0.0,
		-0.5, -0.5, -0.5, 0.0, 0.4472136, -0.8944272, 0.0, 1.0, 1.0,
		// Left face
		0.0, 0.5, 0.0, -0.8944272, 0.4472136, 0.0, 1.0, 0.0, 0.0,
		-0.5, -0.5, -0.5, -0.8944272, 0.4472136, 0.0, 0.0, 1.0, 1.0,
		-0.5, -0.5, 0.5, -0.8944272, 0.4472136, 0.0, 0.0, 1.0, 0.0,
		// Base - first triangle
		-0.5, -0.5, 0.5, 0.0, -1.0, 0.0, 0.2, 0.2, 0.2,
		-0.5, -0.5, -0.5, 0.0, -1.0, 0.0, 0.2, 0.2, 0.2,
		0.5, -0.5, -0.5, 0.0, -1.0, 0.0, 0.3, 0.3, 0.3,
		// Base - second triangle
		-0.5, -0.5, 0.5, 0.0, -1.0, 0.0, 0.2, 0.2, 0.2,
		0.5, -0.5, -0.5, 0.0, -1.0, 0.0, 0.3, 0.3, 0.3,
		0.5, -0.5, 0.5, 0.0, -1.0, 0.0, 0.4, 0.4, 0.4,
	}

	vertexShaderSource = `
#version 410
layout (location = 0) in vec3 position;
layout (location = 1) in vec3 normal;
layout (location = 2) in vec3 color;

uniform mat4 uModel;
uniform mat4 uView;
uniform mat4 uProjection;
uniform mat3 uNormalMatrix;

out vec3 vColor;
out vec3 vNormal;
out vec3 vFragPos;

void main() {
	vec4 worldPos = uModel * vec4(position, 1.0);
	vFragPos = worldPos.xyz;
	vNormal = normalize(uNormalMatrix * normal);
	vColor = color;
	gl_Position = uProjection * uView * worldPos;
}
` + "\x00"

	fragmentShaderSource = `
#version 410
in vec3 vColor;
in vec3 vNormal;
in vec3 vFragPos;

uniform vec3 uLightDir;
uniform vec3 uLightColor;
uniform vec3 uViewPos;

#define MAX_POINT_LIGHTS 4
uniform int uPointLightCount;
uniform vec3 uPointLightPositions[MAX_POINT_LIGHTS];
uniform vec3 uPointLightColors[MAX_POINT_LIGHTS];
uniform float uPointLightIntensity[MAX_POINT_LIGHTS];
uniform float uPointLightRadius[MAX_POINT_LIGHTS];

out vec4 fragColor;

void main() {
	vec3 norm = normalize(vNormal);
	vec3 lightDir = normalize(-uLightDir);
	float diff = max(dot(norm, lightDir), 0.0);

	vec3 viewDir = normalize(uViewPos - vFragPos);
	vec3 halfwayDir = normalize(lightDir + viewDir);
	float spec = pow(max(dot(norm, halfwayDir), 0.0), 32.0);

	vec3 ambient = 0.15 * vColor;
	vec3 diffuse = diff * vColor * uLightColor;
	vec3 specular = 0.25 * spec * uLightColor;
	vec3 color = ambient + diffuse + specular;

	for (int i = 0; i < uPointLightCount; ++i) {
		vec3 lightVec = uPointLightPositions[i] - vFragPos;
		float distanceToLight = length(lightVec);
		if (distanceToLight < uPointLightRadius[i]) {
			vec3 pointDir = normalize(lightVec);
			float attenuation = 1.0 - clamp(distanceToLight / uPointLightRadius[i], 0.0, 1.0);
			float diffP = max(dot(norm, pointDir), 0.0);
			vec3 halfPoint = normalize(pointDir + viewDir);
			float specP = pow(max(dot(norm, halfPoint), 0.0), 48.0);
			vec3 lightCol = uPointLightColors[i] * uPointLightIntensity[i];
			color += (diffP * vColor + specP * vec3(0.7)) * lightCol * attenuation;
		}
	}

	fragColor = vec4(clamp(color, 0.0, 1.0), 1.0);
}
` + "\x00"

	textVertexShaderSource = `
#version 410
layout (location = 0) in vec2 position;
layout (location = 1) in vec2 texCoord;

out vec2 TexCoord;

void main() {
	gl_Position = vec4(position, 0.0, 1.0);
	TexCoord = texCoord;
}
` + "\x00"

	textFragmentShaderSource = `
#version 410
in vec2 TexCoord;
out vec4 fragColor;

uniform sampler2D uTexture;

void main() {
	fragColor = texture(uTexture, TexCoord);
}
` + "\x00"

	screenVertexShaderSource = `
#version 410
layout (location = 0) in vec2 position;
layout (location = 1) in vec2 texCoord;

out vec2 vTexCoord;

void main() {
	vTexCoord = texCoord;
	gl_Position = vec4(position, 0.0, 1.0);
}
` + "\x00"

	screenFragmentShaderSource = `
#version 410
in vec2 vTexCoord;
out vec4 fragColor;

uniform sampler2D uScene;
uniform float uTime;
uniform vec2 uResolution;

float vignette(vec2 uv) {
	float dist = distance(uv, vec2(0.5));
	return smoothstep(0.9, 0.4, dist * 1.2);
}

void main() {
	vec2 uv = vTexCoord;
	vec2 centered = uv - 0.5;
	float radius = dot(centered, centered);

	float barrel = 1.0 + 0.15 * radius;
	vec2 distorted = centered * barrel + 0.5;
	distorted = clamp(distorted, 0.01, 0.99);

	float scanline = 0.92 + 0.08 * sin((uv.y + uTime * 0.75) * uResolution.y);
	float shadow = vignette(uv);

	float chroma = 0.0025;
	vec3 color;
	color.r = texture(uScene, distorted + vec2(chroma, 0.0)).r;
	color.g = texture(uScene, distorted).g;
	color.b = texture(uScene, distorted - vec2(chroma, 0.0)).b;

	color *= scanline * shadow;
	color += 0.02 * sin(uTime * 120.0 + uv.y * 240.0);

	fragColor = vec4(color, 1.0);
}
` + "\x00"
)

var (
	framebufferWidth   = windowWidth
	framebufferHeight  = windowHeight
	screenQuadVertices = []float32{
		-1.0, -1.0, 0.0, 0.0,
		1.0, -1.0, 1.0, 0.0,
		-1.0, 1.0, 0.0, 1.0,
		1.0, 1.0, 1.0, 1.0,
	}
)

func refreshViewport(window *glfw.Window) {
	fbWidth, fbHeight := window.GetFramebufferSize()
	if fbWidth > 0 && fbHeight > 0 {
		framebufferWidth = fbWidth
		framebufferHeight = fbHeight
		gl.Viewport(0, 0, int32(fbWidth), int32(fbHeight))
	}
}

type camera struct {
	position         mgl32.Vec3
	front            mgl32.Vec3
	up               mgl32.Vec3
	right            mgl32.Vec3
	worldUp          mgl32.Vec3
	yaw              float32
	pitch            float32
	movementSpeed    float32
	mouseSensitivity float32
	fov              float32
}

func newCamera(position, up mgl32.Vec3, yaw, pitch float32) *camera {
	cam := &camera{
		position:         position,
		worldUp:          up.Normalize(),
		yaw:              yaw,
		pitch:            pitch,
		movementSpeed:    float32(cameraSpeed),
		mouseSensitivity: float32(mouseSensitivity),
		fov:              45.0,
	}
	cam.updateVectors()
	return cam
}

func (c *camera) viewMatrix() mgl32.Mat4 {
	return mgl32.LookAtV(c.position, c.position.Add(c.front), c.up)
}

func (c *camera) updateVectors() {
	yawRad := mgl32.DegToRad(c.yaw)
	pitchRad := mgl32.DegToRad(c.pitch)

	front := mgl32.Vec3{
		float32(math.Cos(float64(yawRad)) * math.Cos(float64(pitchRad))),
		float32(math.Sin(float64(pitchRad))),
		float32(math.Sin(float64(yawRad)) * math.Cos(float64(pitchRad))),
	}.Normalize()

	c.front = front
	c.right = c.front.Cross(c.worldUp).Normalize()
	c.up = c.right.Cross(c.front).Normalize()
}

func (c *camera) processMouseMovement(xoffset, yoffset float32) {
	xoffset *= c.mouseSensitivity
	yoffset *= c.mouseSensitivity

	c.yaw += xoffset
	c.pitch += yoffset

	if c.pitch > 89.0 {
		c.pitch = 89.0
	}
	if c.pitch < -89.0 {
		c.pitch = -89.0
	}

	c.updateVectors()
}

func (c *camera) processScroll(yoffset float32) {
	c.fov -= yoffset * float32(scrollSensitivity)
	if c.fov < minFOV {
		c.fov = minFOV
	}
	if c.fov > maxFOV {
		c.fov = maxFOV
	}
}

type postProcessor struct {
	fbo               uint32
	colorTex          uint32
	rbo               uint32
	quadVAO           uint32
	quadVBO           uint32
	program           uint32
	width             int
	height            int
	timeUniform       int32
	resolutionUniform int32
	startTime         time.Time
}

func newPostProcessor(width, height int) (*postProcessor, error) {
	program, err := buildProgram(screenVertexShaderSource, screenFragmentShaderSource)
	if err != nil {
		return nil, fmt.Errorf("post process program: %w", err)
	}

	pp := &postProcessor{
		program:   program,
		startTime: time.Now(),
	}

	gl.GenVertexArrays(1, &pp.quadVAO)
	gl.BindVertexArray(pp.quadVAO)

	gl.GenBuffers(1, &pp.quadVBO)
	gl.BindBuffer(gl.ARRAY_BUFFER, pp.quadVBO)
	gl.BufferData(gl.ARRAY_BUFFER, len(screenQuadVertices)*4, gl.Ptr(screenQuadVertices), gl.STATIC_DRAW)

	gl.EnableVertexAttribArray(0)
	gl.VertexAttribPointer(0, 2, gl.FLOAT, false, 4*4, gl.PtrOffset(0))
	gl.EnableVertexAttribArray(1)
	gl.VertexAttribPointer(1, 2, gl.FLOAT, false, 4*4, gl.PtrOffset(2*4))

	gl.GenFramebuffers(1, &pp.fbo)
	gl.GenTextures(1, &pp.colorTex)
	gl.GenRenderbuffers(1, &pp.rbo)

	if err := pp.resize(width, height); err != nil {
		return nil, err
	}

	gl.BindFramebuffer(gl.FRAMEBUFFER, 0)
	gl.BindVertexArray(0)
	gl.BindBuffer(gl.ARRAY_BUFFER, 0)

	gl.UseProgram(pp.program)
	sceneUniform := gl.GetUniformLocation(pp.program, gl.Str("uScene\x00"))
	pp.timeUniform = gl.GetUniformLocation(pp.program, gl.Str("uTime\x00"))
	pp.resolutionUniform = gl.GetUniformLocation(pp.program, gl.Str("uResolution\x00"))
	if sceneUniform < 0 || pp.timeUniform < 0 || pp.resolutionUniform < 0 {
		return nil, fmt.Errorf("post process uniform lookup failed")
	}
	gl.Uniform1i(sceneUniform, 0)

	return pp, nil
}

func (pp *postProcessor) resize(width, height int) error {
	if width <= 0 {
		width = 1
	}
	if height <= 0 {
		height = 1
	}
	pp.width = width
	pp.height = height

	gl.BindFramebuffer(gl.FRAMEBUFFER, pp.fbo)

	gl.BindTexture(gl.TEXTURE_2D, pp.colorTex)
	gl.TexImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, int32(width), int32(height), 0, gl.RGBA, gl.UNSIGNED_BYTE, nil)
	gl.TexParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR)
	gl.TexParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR)
	gl.TexParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE)
	gl.TexParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE)
	gl.FramebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, pp.colorTex, 0)

	gl.BindRenderbuffer(gl.RENDERBUFFER, pp.rbo)
	gl.RenderbufferStorage(gl.RENDERBUFFER, gl.DEPTH24_STENCIL8, int32(width), int32(height))
	gl.FramebufferRenderbuffer(gl.FRAMEBUFFER, gl.DEPTH_STENCIL_ATTACHMENT, gl.RENDERBUFFER, pp.rbo)

	status := gl.CheckFramebufferStatus(gl.FRAMEBUFFER)
	if status != gl.FRAMEBUFFER_COMPLETE {
		return fmt.Errorf("framebuffer incomplete: %d", status)
	}

	gl.BindTexture(gl.TEXTURE_2D, 0)
	gl.BindRenderbuffer(gl.RENDERBUFFER, 0)
	gl.BindFramebuffer(gl.FRAMEBUFFER, 0)

	return nil
}

func (pp *postProcessor) Bind() {
	gl.BindFramebuffer(gl.FRAMEBUFFER, pp.fbo)
	gl.Viewport(0, 0, int32(pp.width), int32(pp.height))
}

func (pp *postProcessor) Unbind(width, height int) {
	gl.BindFramebuffer(gl.FRAMEBUFFER, 0)
	gl.Viewport(0, 0, int32(width), int32(height))
}

func (pp *postProcessor) Render(width, height int) {
	gl.UseProgram(pp.program)
	elapsed := float32(time.Since(pp.startTime).Seconds())
	gl.Uniform1f(pp.timeUniform, elapsed)
	res := [2]float32{float32(width), float32(height)}
	gl.Uniform2fv(pp.resolutionUniform, 1, &res[0])

	gl.ActiveTexture(gl.TEXTURE0)
	gl.BindTexture(gl.TEXTURE_2D, pp.colorTex)

	gl.BindVertexArray(pp.quadVAO)
	gl.DrawArrays(gl.TRIANGLE_STRIP, 0, 4)
	gl.BindVertexArray(0)
}

func (pp *postProcessor) Resize(width, height int) error {
	return pp.resize(width, height)
}

func (pp *postProcessor) Destroy() {
	if pp.program != 0 {
		gl.DeleteProgram(pp.program)
	}
	if pp.quadVBO != 0 {
		gl.DeleteBuffers(1, &pp.quadVBO)
	}
	if pp.quadVAO != 0 {
		gl.DeleteVertexArrays(1, &pp.quadVAO)
	}
	if pp.colorTex != 0 {
		gl.DeleteTextures(1, &pp.colorTex)
	}
	if pp.rbo != 0 {
		gl.DeleteRenderbuffers(1, &pp.rbo)
	}
	if pp.fbo != 0 {
		gl.DeleteFramebuffers(1, &pp.fbo)
	}
}

type console struct {
	logLines     []string
	input        []rune
	isOpen       bool
	textRenderer *textRenderer
}

type pointLight struct {
	position  mgl32.Vec3
	color     mgl32.Vec3
	intensity float32
	radius    float32
}

func newConsole(tr *textRenderer) *console {
	return &console{
		textRenderer: tr,
	}
}

func (c *console) toggle() {
	c.isOpen = !c.isOpen
	if c.isOpen {
		c.logLines = append(c.logLines, ">")
		if len(c.logLines) > consoleMaxLog {
			c.logLines = c.logLines[len(c.logLines)-consoleMaxLog:]
		}
	}
}

func (c *console) appendLog(line string) {
	c.logLines = append(c.logLines, line)
	if len(c.logLines) > consoleMaxLog {
		c.logLines = c.logLines[len(c.logLines)-consoleMaxLog:]
	}
}

func (c *console) submit() {
	command := strings.TrimSpace(string(c.input))
	c.input = c.input[:0]
	switch command {
	case "":
		c.appendLog(">")
	case "help":
		c.appendLog("Commands: help, cow")
		c.appendLog(">")
	case "cow":
		c.appendLog("        ^__^")
		c.appendLog("        (oo)\\_______")
		c.appendLog("        (__)\\       )\\/\\")
		c.appendLog("            ||----w |")
		c.appendLog("            ||     ||")
		c.appendLog(">")
	default:
		c.appendLog(fmt.Sprintf("Unknown command: %s", command))
		c.appendLog(">")
	}
}

func (c *console) handleRune(r rune) {
	c.input = append(c.input, r)
}

func (c *console) backspace() {
	if len(c.input) > 0 {
		c.input = c.input[:len(c.input)-1]
	}
}

func (c *console) render(width, height int) {
	if !c.isOpen || c.textRenderer == nil {
		return
	}

	lines := append([]string{}, c.logLines...)
	current := ">" + string(c.input)
	if len(lines) == 0 || lines[len(lines)-1] != ">" {
		lines = append(lines, current)
	} else {
		lines[len(lines)-1] = current
	}

	content := strings.Join(lines, "\n")
	if err := c.textRenderer.UpdateText(content); err != nil {
		log.Printf("console text update failed: %v", err)
		return
	}

	margin := float32(16.0)
	boxHeight := float32(height) * 0.4
	gl.Enable(gl.BLEND)
	gl.BlendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA)
	gl.Disable(gl.DEPTH_TEST)

	gl.Enable(gl.SCISSOR_TEST)
	gl.Scissor(0, int32(height-int(boxHeight)-int(margin)), int32(width), int32(int(boxHeight)+int(margin)))
	gl.ClearColor(0, 0, 0, 0.6)
	gl.Clear(gl.COLOR_BUFFER_BIT)
	gl.Disable(gl.SCISSOR_TEST)

	marginPx := float32(16.0)
	c.textRenderer.RenderAt(width, height, marginPx, marginPx)
}

func parseMTL(path string) (map[string]mgl32.Vec3, error) {
	file, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer file.Close()

	scanner := bufio.NewScanner(file)
	materials := make(map[string]mgl32.Vec3)
	current := ""
	for scanner.Scan() {
		line := strings.TrimSpace(scanner.Text())
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		fields := strings.Fields(line)
		if len(fields) == 0 {
			continue
		}
		switch fields[0] {
		case "newmtl":
			if len(fields) >= 2 {
				current = fields[1]
			}
		case "Kd":
			if len(fields) >= 4 && current != "" {
				r, err1 := strconv.ParseFloat(fields[1], 32)
				g, err2 := strconv.ParseFloat(fields[2], 32)
				b, err3 := strconv.ParseFloat(fields[3], 32)
				if err1 == nil && err2 == nil && err3 == nil {
					materials[current] = mgl32.Vec3{float32(r), float32(g), float32(b)}
				}
			}
		}
	}
	if err := scanner.Err(); err != nil {
		return nil, err
	}
	return materials, nil
}

func parseOBJIndex(component string, length int) (int, error) {
	if component == "" {
		return -1, nil
	}
	value, err := strconv.Atoi(component)
	if err != nil {
		return 0, err
	}
	var idx int
	switch {
	case value > 0:
		idx = value - 1
	case value < 0:
		idx = length + value
	default:
		return -1, nil
	}
	if idx < 0 || idx >= length {
		return 0, fmt.Errorf("index %d out of range [0,%d)", idx, length)
	}
	return idx, nil
}

func loadOBJ(path string) ([]float32, error) {
	file, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer file.Close()

	scanner := bufio.NewScanner(file)
	var positions []mgl32.Vec3
	var normals []mgl32.Vec3
	var texcoords []mgl32.Vec2
	var vertices []float32
	materialColors := make(map[string]mgl32.Vec3)
	currentColor := mgl32.Vec3{0.85, 0.85, 0.9}
	baseDir := filepath.Dir(path)

	for scanner.Scan() {
		line := strings.TrimSpace(scanner.Text())
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		fields := strings.Fields(line)
		if len(fields) == 0 {
			continue
		}

		switch fields[0] {
		case "mtllib":
			for _, mtlName := range fields[1:] {
				mtlPath := filepath.Join(baseDir, mtlName)
				if mats, err := parseMTL(mtlPath); err == nil {
					for k, v := range mats {
						materialColors[k] = v
					}
				} else {
					log.Printf("failed to load mtl %s: %v", mtlPath, err)
				}
			}
		case "usemtl":
			if len(fields) >= 2 {
				if col, ok := materialColors[fields[1]]; ok {
					currentColor = col
				}
			}
		case "v":
			if len(fields) < 4 {
				continue
			}
			x, err1 := strconv.ParseFloat(fields[1], 32)
			y, err2 := strconv.ParseFloat(fields[2], 32)
			z, err3 := strconv.ParseFloat(fields[3], 32)
			if err1 != nil || err2 != nil || err3 != nil {
				continue
			}
			positions = append(positions, mgl32.Vec3{float32(x), float32(y), float32(z)})
		case "vn":
			if len(fields) < 4 {
				continue
			}
			x, err1 := strconv.ParseFloat(fields[1], 32)
			y, err2 := strconv.ParseFloat(fields[2], 32)
			z, err3 := strconv.ParseFloat(fields[3], 32)
			if err1 != nil || err2 != nil || err3 != nil {
				continue
			}
			normals = append(normals, mgl32.Vec3{float32(x), float32(y), float32(z)})
		case "vt":
			if len(fields) < 3 {
				continue
			}
			u, err1 := strconv.ParseFloat(fields[1], 32)
			v, err2 := strconv.ParseFloat(fields[2], 32)
			if err1 != nil || err2 != nil {
				continue
			}
			texcoords = append(texcoords, mgl32.Vec2{float32(u), float32(v)})
		case "f":
			if len(fields) < 4 {
				continue
			}
			type faceIndex struct{ v, vt, vn int }
			var face []faceIndex
			for _, token := range fields[1:] {
				parts := strings.Split(token, "/")
				var idx faceIndex
				if len(parts) > 0 && parts[0] != "" {
					if posIdx, err := parseOBJIndex(parts[0], len(positions)); err == nil {
						idx.v = posIdx
					} else {
						continue
					}
				} else {
					continue
				}
				if len(parts) > 1 && parts[1] != "" {
					if texIdx, err := parseOBJIndex(parts[1], len(texcoords)); err == nil {
						idx.vt = texIdx
					}
				} else {
					idx.vt = -1
				}
				if len(parts) > 2 && parts[2] != "" {
					if normIdx, err := parseOBJIndex(parts[2], len(normals)); err == nil {
						idx.vn = normIdx
					}
				} else {
					idx.vn = -1
				}
				face = append(face, idx)
			}

			if len(face) < 3 {
				continue
			}

			for i := 1; i+1 < len(face); i++ {
				tri := [3]faceIndex{face[0], face[i], face[i+1]}
				var faceNormal mgl32.Vec3
				needNormal := false
				for _, fIdx := range tri {
					if fIdx.vn < 0 || fIdx.vn >= len(normals) {
						needNormal = true
						break
					}
				}
				if needNormal {
					p0 := positions[tri[0].v]
					p1 := positions[tri[1].v]
					p2 := positions[tri[2].v]
					faceNormal = p1.Sub(p0).Cross(p2.Sub(p0)).Normalize()
				}

				for _, fIdx := range tri {
					pos := positions[fIdx.v]
					norm := faceNormal
					if !needNormal && fIdx.vn >= 0 && fIdx.vn < len(normals) {
						norm = normals[fIdx.vn].Normalize()
					}
					color := currentColor
					vertices = append(vertices,
						pos.X(), pos.Y(), pos.Z(),
						norm.X(), norm.Y(), norm.Z(),
						color.X(), color.Y(), color.Z(),
					)
				}
			}
		}
	}

	if err := scanner.Err(); err != nil {
		return nil, err
	}

	if len(vertices) == 0 {
		return nil, fmt.Errorf("no geometry found in %s", path)
	}

	return vertices, nil
}

type textRenderer struct {
	program        uint32
	vao            uint32
	vbo            uint32
	texture        uint32
	samplerUniform int32
	width          int32
	height         int32
}

func newTextRenderer() (*textRenderer, error) {
	program, err := buildProgram(textVertexShaderSource, textFragmentShaderSource)
	if err != nil {
		return nil, err
	}

	var vao uint32
	gl.GenVertexArrays(1, &vao)
	gl.BindVertexArray(vao)

	var vbo uint32
	gl.GenBuffers(1, &vbo)
	gl.BindBuffer(gl.ARRAY_BUFFER, vbo)
	gl.BufferData(gl.ARRAY_BUFFER, 6*4*4, nil, gl.DYNAMIC_DRAW)

	gl.EnableVertexAttribArray(0)
	gl.VertexAttribPointer(0, 2, gl.FLOAT, false, 4*4, gl.PtrOffset(0))
	gl.EnableVertexAttribArray(1)
	gl.VertexAttribPointer(1, 2, gl.FLOAT, false, 4*4, gl.PtrOffset(2*4))

	var texture uint32
	gl.GenTextures(1, &texture)
	gl.BindTexture(gl.TEXTURE_2D, texture)
	gl.TexParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR)
	gl.TexParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR)
	gl.TexParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE)
	gl.TexParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE)

	tr := &textRenderer{
		program: program,
		vao:     vao,
		vbo:     vbo,
		texture: texture,
	}

	gl.UseProgram(tr.program)
	location := gl.GetUniformLocation(tr.program, gl.Str("uTexture\x00"))
	tr.samplerUniform = location
	gl.Uniform1i(location, 0)

	return tr, nil
}

func (tr *textRenderer) UpdateText(content string) error {
	if content == "" {
		content = " "
	}

	img, width, height := rasterizeText(content)
	if width == 0 || height == 0 {
		return nil
	}

	tr.width = int32(width)
	tr.height = int32(height)

	gl.BindTexture(gl.TEXTURE_2D, tr.texture)
	gl.TexImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, tr.width, tr.height, 0, gl.RGBA, gl.UNSIGNED_BYTE, gl.Ptr(img.Pix))

	return nil
}

func (tr *textRenderer) RenderAt(viewportWidth, viewportHeight int, topLeftX, topLeftY float32) {
	if tr.texture == 0 || tr.width == 0 || tr.height == 0 || viewportWidth <= 0 || viewportHeight <= 0 {
		return
	}

	w := float32(viewportWidth)
	h := float32(viewportHeight)
	textW := float32(tr.width)
	textH := float32(tr.height)

	x0 := topLeftX
	if x0+textW > w {
		x0 = w - textW
	}
	if x0 < 0 {
		x0 = 0
	}

	top := topLeftY
	if top < 0 {
		top = 0
	}
	if top > h-textH {
		top = h - textH
	}
	y0 := h - textH - top

	vertices := [...]float32{
		pixelToClip(x0, w), pixelToClip(y0, h), 0.0, 1.0,
		pixelToClip(x0+textW, w), pixelToClip(y0, h), 1.0, 1.0,
		pixelToClip(x0+textW, w), pixelToClip(y0+textH, h), 1.0, 0.0,

		pixelToClip(x0, w), pixelToClip(y0, h), 0.0, 1.0,
		pixelToClip(x0+textW, w), pixelToClip(y0+textH, h), 1.0, 0.0,
		pixelToClip(x0, w), pixelToClip(y0+textH, h), 0.0, 0.0,
	}

	gl.UseProgram(tr.program)
	gl.ActiveTexture(gl.TEXTURE0)
	gl.BindTexture(gl.TEXTURE_2D, tr.texture)

	gl.BindVertexArray(tr.vao)
	gl.BindBuffer(gl.ARRAY_BUFFER, tr.vbo)
	gl.BufferSubData(gl.ARRAY_BUFFER, 0, len(vertices)*4, gl.Ptr(vertices[:]))
	gl.DrawArrays(gl.TRIANGLES, 0, 6)
}

func (tr *textRenderer) Destroy() {
	if tr.texture != 0 {
		gl.DeleteTextures(1, &tr.texture)
	}
	if tr.vbo != 0 {
		gl.DeleteBuffers(1, &tr.vbo)
	}
	if tr.vao != 0 {
		gl.DeleteVertexArrays(1, &tr.vao)
	}
	if tr.program != 0 {
		gl.DeleteProgram(tr.program)
	}
}

func pixelToClip(value, size float32) float32 {
	return (value/size)*2 - 1
}

func rasterizeText(content string) (*image.RGBA, int, int) {
	face := basicfont.Face7x13
	metrics := face.Metrics()

	drawer := font.Drawer{
		Face: face,
	}

	lines := strings.Split(content, "\n")
	lineHeight := (metrics.Ascent + metrics.Descent).Ceil()
	if lineHeight <= 0 {
		lineHeight = int(face.Height)
		if lineHeight <= 0 {
			lineHeight = 14
		}
	}

	width := 1
	for _, line := range lines {
		advance := drawer.MeasureString(line)
		if w := advance.Round(); w > width {
			width = w
		}
	}

	height := lineHeight * len(lines)
	if height <= 0 {
		height = lineHeight
	}

	img := image.NewRGBA(image.Rect(0, 0, width, height))
	draw.Draw(img, img.Bounds(), image.Transparent, image.Point{}, draw.Src)

	drawer.Dst = img
	drawer.Src = image.NewUniform(color.RGBA{G: 255, A: 255})
	baseline := metrics.Ascent.Ceil()
	if baseline <= 0 {
		baseline = lineHeight
	}
	for i, line := range lines {
		drawer.Dot = fixed.P(0, baseline+i*lineHeight)
		drawer.DrawString(line)
	}

	return img, width, height
}

func init() {
	// GLFW and OpenGL must run on the main OS thread.
	runtime.LockOSThread()
}

func main() {
	if err := glfw.Init(); err != nil {
		log.Fatalf("failed to initialize GLFW: %v", err)
	}
	defer glfw.Terminate()

	glfw.WindowHint(glfw.ContextVersionMajor, 4)
	glfw.WindowHint(glfw.ContextVersionMinor, 1)
	glfw.WindowHint(glfw.OpenGLProfile, glfw.OpenGLCoreProfile)
	glfw.WindowHint(glfw.OpenGLForwardCompatible, glfw.True)

	window, err := glfw.CreateWindow(windowWidth, windowHeight, windowTitle, nil, nil)
	if err != nil {
		log.Fatalf("failed to create window: %v", err)
	}
	defer window.Destroy()

	window.MakeContextCurrent()
	glfw.SwapInterval(1)

	if err := gl.Init(); err != nil {
		log.Fatalf("failed to initialize OpenGL bindings: %v", err)
	}

	refreshViewport(window)

	window.SetInputMode(glfw.CursorMode, glfw.CursorDisabled)

	gl.Enable(gl.BLEND)
	gl.BlendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA)
	gl.Enable(gl.DEPTH_TEST)

	program, err := buildProgram(vertexShaderSource, fragmentShaderSource)
	if err != nil {
		log.Fatalf("failed to create shader program: %v", err)
	}
	defer gl.DeleteProgram(program)

	meshVertices := pyramidVertices
	const treeObjPath = "models/low_poly_tree/Lowpoly_tree_sample.obj"
	if loaded, err := loadOBJ(treeObjPath); err != nil {
		log.Printf("failed to load %s: %v", treeObjPath, err)
	} else {
		meshVertices = loaded
		log.Printf("loaded %s with %d vertices", treeObjPath, len(meshVertices)/9)
	}
	vertexCount := int32(len(meshVertices) / 9)

	var vao uint32
	gl.GenVertexArrays(1, &vao)
	gl.BindVertexArray(vao)
	defer gl.DeleteVertexArrays(1, &vao)

	var vbo uint32
	gl.GenBuffers(1, &vbo)
	gl.BindBuffer(gl.ARRAY_BUFFER, vbo)
	gl.BufferData(gl.ARRAY_BUFFER, len(meshVertices)*4, gl.Ptr(meshVertices), gl.STATIC_DRAW)
	defer gl.DeleteBuffers(1, &vbo)

	gl.EnableVertexAttribArray(0)
	gl.VertexAttribPointer(0, 3, gl.FLOAT, false, 9*4, gl.PtrOffset(0))
	gl.EnableVertexAttribArray(1)
	gl.VertexAttribPointer(1, 3, gl.FLOAT, false, 9*4, gl.PtrOffset(3*4))
	gl.EnableVertexAttribArray(2)
	gl.VertexAttribPointer(2, 3, gl.FLOAT, false, 9*4, gl.PtrOffset(6*4))

	modelLocation := gl.GetUniformLocation(program, gl.Str("uModel\x00"))
	viewLocation := gl.GetUniformLocation(program, gl.Str("uView\x00"))
	projectionLocation := gl.GetUniformLocation(program, gl.Str("uProjection\x00"))
	normalMatrixLocation := gl.GetUniformLocation(program, gl.Str("uNormalMatrix\x00"))
	lightDirLocation := gl.GetUniformLocation(program, gl.Str("uLightDir\x00"))
	lightColorLocation := gl.GetUniformLocation(program, gl.Str("uLightColor\x00"))
	viewPosLocation := gl.GetUniformLocation(program, gl.Str("uViewPos\x00"))

	uniforms := map[string]int32{
		"uModel":        modelLocation,
		"uView":         viewLocation,
		"uProjection":   projectionLocation,
		"uNormalMatrix": normalMatrixLocation,
		"uLightDir":     lightDirLocation,
		"uLightColor":   lightColorLocation,
		"uViewPos":      viewPosLocation,
	}

	for name, location := range uniforms {
		if location < 0 {
			log.Fatalf("failed to get %s uniform location", name)
		}
	}

	pointLightCountLocation := gl.GetUniformLocation(program, gl.Str("uPointLightCount\x00"))
	pointLightPositionsLocation := gl.GetUniformLocation(program, gl.Str("uPointLightPositions[0]\x00"))
	pointLightColorsLocation := gl.GetUniformLocation(program, gl.Str("uPointLightColors[0]\x00"))
	pointLightIntensityLocation := gl.GetUniformLocation(program, gl.Str("uPointLightIntensity[0]\x00"))
	pointLightRadiusLocation := gl.GetUniformLocation(program, gl.Str("uPointLightRadius[0]\x00"))

	if pointLightCountLocation < 0 || pointLightPositionsLocation < 0 || pointLightColorsLocation < 0 || pointLightIntensityLocation < 0 || pointLightRadiusLocation < 0 {
		log.Fatalf("failed to get point light uniform locations")
	}

	lightDirection := mgl32.Vec3{0.3, 1.0, 0.6}.Normalize()
	lightColor := mgl32.Vec3{1.0, 0.95, 0.85}
	gl.UseProgram(program)
	gl.Uniform3fv(lightDirLocation, 1, &lightDirection[0])
	gl.Uniform3fv(lightColorLocation, 1, &lightColor[0])

	pointLights := []pointLight{
		{position: mgl32.Vec3{4, 3, 0}, color: mgl32.Vec3{1.0, 0.6, 0.3}, intensity: 1.1, radius: 10.0},
		{position: mgl32.Vec3{-4, 2.5, -3}, color: mgl32.Vec3{0.3, 0.8, 1.0}, intensity: 0.9, radius: 12.0},
		{position: mgl32.Vec3{0, 4, 4}, color: mgl32.Vec3{0.6, 1.0, 0.4}, intensity: 1.0, radius: 9.0},
	}

	postFX, err := newPostProcessor(framebufferWidth, framebufferHeight)
	if err != nil {
		log.Fatalf("failed to create post processor: %v", err)
	}
	defer postFX.Destroy()

	consoleTextRenderer, err := newTextRenderer()
	if err != nil {
		log.Fatalf("failed to create console renderer: %v", err)
	}
	defer consoleTextRenderer.Destroy()
	devConsole := newConsole(consoleTextRenderer)
	devConsole.appendLog("Console ready. Press ` to toggle.")

	window.SetFramebufferSizeCallback(func(w *glfw.Window, _, _ int) {
		refreshViewport(w)
		if err := postFX.Resize(framebufferWidth, framebufferHeight); err != nil {
			log.Printf("failed to resize post processor: %v", err)
		}
	})

	cam := newCamera(mgl32.Vec3{0, 1.5, 3.5}, mgl32.Vec3{0, 1, 0}, -90.0, -20.0)
	lastX := float64(windowWidth) / 2.0
	lastY := float64(windowHeight) / 2.0
	firstMouse := true
	cursorCaptured := true

	window.SetCursorPosCallback(func(_ *glfw.Window, xpos, ypos float64) {
		if devConsole.isOpen {
			return
		}
		if !cursorCaptured {
			return
		}
		if firstMouse {
			lastX = xpos
			lastY = ypos
			firstMouse = false
			return
		}

		xoffset := float32(xpos - lastX)
		yoffset := float32(lastY - ypos)
		lastX = xpos
		lastY = ypos

		cam.processMouseMovement(xoffset, yoffset)
	})

	window.SetScrollCallback(func(_ *glfw.Window, _, yoff float64) {
		cam.processScroll(float32(yoff))
	})

	window.SetMouseButtonCallback(func(w *glfw.Window, button glfw.MouseButton, action glfw.Action, _ glfw.ModifierKey) {
		if devConsole.isOpen {
			return
		}
		if button == glfw.MouseButtonRight && action == glfw.Press {
			cursorCaptured = !cursorCaptured
			if cursorCaptured {
				firstMouse = true
				w.SetInputMode(glfw.CursorMode, glfw.CursorDisabled)
			} else {
				w.SetInputMode(glfw.CursorMode, glfw.CursorNormal)
			}
		}
	})

	window.SetCharCallback(func(_ *glfw.Window, char rune) {
		if !devConsole.isOpen {
			return
		}
		if char >= 32 && char <= 126 {
			devConsole.handleRune(char)
		}
	})

	window.SetKeyCallback(func(w *glfw.Window, key glfw.Key, scancode int, action glfw.Action, mods glfw.ModifierKey) {
		switch key {
		case glfw.KeyGraveAccent:
			if action == glfw.Press {
				devConsole.toggle()
				if devConsole.isOpen {
					w.SetInputMode(glfw.CursorMode, glfw.CursorNormal)
					cursorCaptured = false
				} else {
					w.SetInputMode(glfw.CursorMode, glfw.CursorDisabled)
					cursorCaptured = true
					firstMouse = true
				}
			}
		case glfw.KeyBackspace:
			if devConsole.isOpen && (action == glfw.Press || action == glfw.Repeat) {
				devConsole.backspace()
			}
		case glfw.KeyEnter:
			if devConsole.isOpen && action == glfw.Press {
				devConsole.submit()
			}
		case glfw.KeyEscape:
			if devConsole.isOpen && action == glfw.Press {
				devConsole.isOpen = false
				cursorCaptured = true
				firstMouse = true
				w.SetInputMode(glfw.CursorMode, glfw.CursorDisabled)
			}
		}
	})

	fpsOverlay, err := newTextRenderer()
	if err != nil {
		log.Fatalf("failed to create text renderer: %v", err)
	}
	defer fpsOverlay.Destroy()
	if err := fpsOverlay.UpdateText("FPS: 0.0"); err != nil {
		log.Printf("failed to prepare fps text: %v", err)
	}

	frameCount := 0
	lastFPSUpdate := time.Now()
	lastFrameTime := time.Now()
	var rotation float32
	const rotationSpeed = float32(math.Pi / 3) // radians per second
	currentSpeed := float32(0)
	totalRuntime := float32(0)

	for !window.ShouldClose() {
		glfw.PollEvents()
		frameCount++

		now := time.Now()
		deltaSeconds := float32(now.Sub(lastFrameTime).Seconds())
		lastFrameTime = now
		rotation += rotationSpeed * deltaSeconds
		totalRuntime += deltaSeconds

		activeLights := len(pointLights)
		if activeLights > maxPointLights {
			activeLights = maxPointLights
		}
		for i := 0; i < activeLights; i++ {
			angle := totalRuntime*0.6 + float32(i)*2.0*float32(math.Pi)/float32(activeLights)
			pointLights[i].position = mgl32.Vec3{
				float32(math.Cos(float64(angle))) * 6.0,
				2.5 + float32(math.Sin(float64(angle*0.7)))*1.5,
				float32(math.Sin(float64(angle))) * 6.0,
			}
		}
		prevCamPos := cam.position

		if window.GetKey(glfw.KeyEscape) == glfw.Press {
			window.SetShouldClose(true)
		}

		moveDir := mgl32.Vec3{}
		if window.GetKey(glfw.KeyW) == glfw.Press {
			moveDir = moveDir.Add(cam.front)
		}
		if window.GetKey(glfw.KeyS) == glfw.Press {
			moveDir = moveDir.Sub(cam.front)
		}
		if window.GetKey(glfw.KeyA) == glfw.Press {
			moveDir = moveDir.Sub(cam.right)
		}
		if window.GetKey(glfw.KeyD) == glfw.Press {
			moveDir = moveDir.Add(cam.right)
		}
		if window.GetKey(glfw.KeySpace) == glfw.Press {
			moveDir = moveDir.Add(cam.worldUp)
		}
		if window.GetKey(glfw.KeyLeftControl) == glfw.Press {
			moveDir = moveDir.Sub(cam.worldUp)
		}

		if moveDir.Len() > 0 {
			speed := cam.movementSpeed
			if window.GetKey(glfw.KeyLeftShift) == glfw.Press {
				speed *= 1.8
			}
			moveDir = moveDir.Normalize()
			cam.position = cam.position.Add(moveDir.Mul(speed * deltaSeconds))
		}
		displacement := cam.position.Sub(prevCamPos)
		if deltaSeconds > 0 {
			currentSpeed = displacement.Len() / deltaSeconds
		}

		positionsData := make([]float32, maxPointLights*3)
		colorsData := make([]float32, maxPointLights*3)
		intensityData := make([]float32, maxPointLights)
		radiusData := make([]float32, maxPointLights)
		for i := 0; i < maxPointLights; i++ {
			if i < len(pointLights) {
				pl := pointLights[i]
				positionsData[i*3+0] = pl.position.X()
				positionsData[i*3+1] = pl.position.Y()
				positionsData[i*3+2] = pl.position.Z()
				colorsData[i*3+0] = pl.color.X()
				colorsData[i*3+1] = pl.color.Y()
				colorsData[i*3+2] = pl.color.Z()
				intensityData[i] = pl.intensity
				radiusData[i] = pl.radius
			} else {
				intensityData[i] = 0
				radiusData[i] = 1
			}
		}

		if framebufferWidth == 0 {
			framebufferWidth = 1
		}
		if framebufferHeight == 0 {
			framebufferHeight = 1
		}
		aspect := float32(framebufferWidth) / float32(framebufferHeight)
		projection := mgl32.Perspective(mgl32.DegToRad(cam.fov), aspect, 0.1, 100.0)
		view := cam.viewMatrix()
		tilt := mgl32.HomogRotate3DX(rotation * 0.5)
		spin := mgl32.HomogRotate3DY(rotation)
		model := spin.Mul4(tilt)
		normalMatrix := model.Mat3().Inv().Transpose()

		gl.UseProgram(program)
		gl.Uniform1i(pointLightCountLocation, int32(activeLights))
		gl.Uniform3fv(pointLightPositionsLocation, int32(maxPointLights), &positionsData[0])
		gl.Uniform3fv(pointLightColorsLocation, int32(maxPointLights), &colorsData[0])
		gl.Uniform1fv(pointLightIntensityLocation, int32(maxPointLights), &intensityData[0])
		gl.Uniform1fv(pointLightRadiusLocation, int32(maxPointLights), &radiusData[0])
		gl.UniformMatrix4fv(modelLocation, 1, false, &model[0])
		gl.UniformMatrix4fv(viewLocation, 1, false, &view[0])
		gl.UniformMatrix4fv(projectionLocation, 1, false, &projection[0])
		gl.UniformMatrix3fv(normalMatrixLocation, 1, false, &normalMatrix[0])
		gl.Uniform3fv(viewPosLocation, 1, &cam.position[0])

		elapsed := now.Sub(lastFPSUpdate)
		if elapsed >= time.Second {
			fps := float64(frameCount) / elapsed.Seconds()
			frameCount = 0
			lastFPSUpdate = now
			statsText := fmt.Sprintf(
				"FPS: %.1f\nSpeed: %.2f u/s\nYaw: %.1f deg Pitch: %.1f deg",
				fps,
				float64(currentSpeed),
				float64(cam.yaw),
				float64(cam.pitch),
			)
			if err := fpsOverlay.UpdateText(statsText); err != nil {
				log.Printf("failed to update stats text: %v", err)
			}
		}

		gl.Enable(gl.DEPTH_TEST)
		postFX.Bind()

		gl.ClearColor(0.05, 0.05, 0.08, 1.0)
		gl.Clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT)
		gl.BindVertexArray(vao)
		gl.DrawArrays(gl.TRIANGLES, 0, vertexCount)
		gl.BindVertexArray(0)

		postFX.Unbind(framebufferWidth, framebufferHeight)
		gl.Disable(gl.DEPTH_TEST)
		postFX.Render(framebufferWidth, framebufferHeight)

		minimapX := framebufferWidth - minimapSize - minimapMargin
		if minimapX < minimapMargin {
			minimapX = minimapMargin
		}
		minimapY := minimapMargin
		gl.Enable(gl.SCISSOR_TEST)
		gl.Scissor(int32(minimapX), int32(minimapY), int32(minimapSize), int32(minimapSize))
		gl.ClearColor(0.08, 0.12, 0.08, 1.0)
		gl.Clear(gl.COLOR_BUFFER_BIT)
		gl.Disable(gl.SCISSOR_TEST)

		gl.Enable(gl.DEPTH_TEST)
		gl.Viewport(int32(minimapX), int32(minimapY), int32(minimapSize), int32(minimapSize))

		topHeight := float32(minimapHeight)
		topPos := cam.position.Add(mgl32.Vec3{0, topHeight, 0})
		flatForward := mgl32.Vec3{cam.front.X(), 0, cam.front.Z()}
		if flatForward.Len() < 0.0001 {
			flatForward = mgl32.Vec3{0, 0, -1}
		}
		upMini := flatForward.Normalize()
		projectionMini := mgl32.Ortho(
			float32(-minimapRange),
			float32(minimapRange),
			float32(-minimapRange),
			float32(minimapRange),
			0.1,
			100.0,
		)
		viewMini := mgl32.LookAtV(topPos, cam.position, upMini)

		gl.UseProgram(program)
		gl.UniformMatrix4fv(modelLocation, 1, false, &model[0])
		gl.UniformMatrix4fv(viewLocation, 1, false, &viewMini[0])
		gl.UniformMatrix4fv(projectionLocation, 1, false, &projectionMini[0])
		gl.UniformMatrix3fv(normalMatrixLocation, 1, false, &normalMatrix[0])
		gl.Uniform3fv(viewPosLocation, 1, &topPos[0])

		gl.BindVertexArray(vao)
		gl.Clear(gl.DEPTH_BUFFER_BIT)
		gl.DrawArrays(gl.TRIANGLES, 0, vertexCount)
		gl.BindVertexArray(0)

		gl.Disable(gl.DEPTH_TEST)
		gl.Viewport(0, 0, int32(framebufferWidth), int32(framebufferHeight))

		if devConsole.isOpen {
			devConsole.render(framebufferWidth, framebufferHeight)
		}

		statsMargin := float32(textMargin)
		statsX := float32(framebufferWidth) - float32(fpsOverlay.width) - statsMargin
		if statsX < statsMargin {
			statsX = statsMargin
		}
		fpsOverlay.RenderAt(framebufferWidth, framebufferHeight, statsX, statsMargin)

		window.SwapBuffers()
	}
}

func buildProgram(vertexSrc, fragmentSrc string) (uint32, error) {
	vertexShader, err := compileShader(vertexSrc, gl.VERTEX_SHADER)
	if err != nil {
		return 0, fmt.Errorf("vertex shader: %w", err)
	}
	defer gl.DeleteShader(vertexShader)

	fragmentShader, err := compileShader(fragmentSrc, gl.FRAGMENT_SHADER)
	if err != nil {
		return 0, fmt.Errorf("fragment shader: %w", err)
	}
	defer gl.DeleteShader(fragmentShader)

	program := gl.CreateProgram()
	gl.AttachShader(program, vertexShader)
	gl.AttachShader(program, fragmentShader)
	gl.LinkProgram(program)

	var status int32
	gl.GetProgramiv(program, gl.LINK_STATUS, &status)
	if status == gl.FALSE {
		var logLength int32
		gl.GetProgramiv(program, gl.INFO_LOG_LENGTH, &logLength)

		infoLog := make([]byte, logLength+1)
		gl.GetProgramInfoLog(program, logLength, nil, &infoLog[0])
		gl.DeleteProgram(program)
		return 0, fmt.Errorf("link failed: %s", infoLog)
	}

	return program, nil
}

func compileShader(source string, shaderType uint32) (uint32, error) {
	shader := gl.CreateShader(shaderType)
	csources, free := gl.Strs(source)
	gl.ShaderSource(shader, 1, csources, nil)
	free()
	gl.CompileShader(shader)

	var status int32
	gl.GetShaderiv(shader, gl.COMPILE_STATUS, &status)
	if status == gl.FALSE {
		var logLength int32
		gl.GetShaderiv(shader, gl.INFO_LOG_LENGTH, &logLength)

		infoLog := make([]byte, logLength+1)
		gl.GetShaderInfoLog(shader, logLength, nil, &infoLog[0])
		gl.DeleteShader(shader)
		return 0, fmt.Errorf("compile failed: %s", infoLog)
	}

	return shader, nil
}
