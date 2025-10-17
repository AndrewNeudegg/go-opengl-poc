package main

import (
	"fmt"
	"image"
	"image/color"
	"image/draw"
	"log"
	"math"
	"runtime"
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

out vec4 fragColor;

void main() {
	vec3 norm = normalize(vNormal);
	vec3 lightDir = normalize(-uLightDir);
	float diff = max(dot(norm, lightDir), 0.0);

	vec3 viewDir = normalize(uViewPos - vFragPos);
	vec3 halfwayDir = normalize(lightDir + viewDir);
	float spec = pow(max(dot(norm, halfwayDir), 0.0), 32.0);

	vec3 ambient = 0.2 * vColor;
	vec3 diffuse = diff * vColor * uLightColor;
	vec3 specular = 0.3 * spec * uLightColor;

	vec3 result = clamp(ambient + diffuse + specular, 0.0, 1.0);
	fragColor = vec4(result, 1.0);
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
)

var (
	framebufferWidth  = windowWidth
	framebufferHeight = windowHeight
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

func (tr *textRenderer) Render(viewportWidth, viewportHeight int) {
	if tr.texture == 0 || tr.width == 0 || tr.height == 0 || viewportWidth <= 0 || viewportHeight <= 0 {
		return
	}

	w := float32(viewportWidth)
	h := float32(viewportHeight)
	textW := float32(tr.width)
	textH := float32(tr.height)
	margin := float32(textMargin)

	x0 := w - textW - margin
	y0 := h - textH - margin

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

	advance := drawer.MeasureString(content)
	width := advance.Round()
	if width <= 0 {
		width = 1
	}

	height := (metrics.Ascent + metrics.Descent).Ceil()
	if height <= 0 {
		height = 1
	}

	img := image.NewRGBA(image.Rect(0, 0, width, height))
	draw.Draw(img, img.Bounds(), image.Transparent, image.Point{}, draw.Src)

	drawer.Dst = img
	drawer.Src = image.NewUniform(color.RGBA{G: 255, A: 255})
	drawer.Dot = fixed.P(0, metrics.Ascent.Ceil())
	drawer.DrawString(content)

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

	window.SetFramebufferSizeCallback(func(w *glfw.Window, _, _ int) {
		refreshViewport(w)
	})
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

	var vao uint32
	gl.GenVertexArrays(1, &vao)
	gl.BindVertexArray(vao)
	defer gl.DeleteVertexArrays(1, &vao)

	var vbo uint32
	gl.GenBuffers(1, &vbo)
	gl.BindBuffer(gl.ARRAY_BUFFER, vbo)
	gl.BufferData(gl.ARRAY_BUFFER, len(pyramidVertices)*4, gl.Ptr(pyramidVertices), gl.STATIC_DRAW)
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

	lightDirection := mgl32.Vec3{0.3, 1.0, 0.6}.Normalize()
	lightColor := mgl32.Vec3{1.0, 0.95, 0.85}
	gl.UseProgram(program)
	gl.Uniform3fv(lightDirLocation, 1, &lightDirection[0])
	gl.Uniform3fv(lightColorLocation, 1, &lightColor[0])

	cam := newCamera(mgl32.Vec3{0, 1.5, 3.5}, mgl32.Vec3{0, 1, 0}, -90.0, -20.0)
	lastX := float64(windowWidth) / 2.0
	lastY := float64(windowHeight) / 2.0
	firstMouse := true

	window.SetCursorPosCallback(func(_ *glfw.Window, xpos, ypos float64) {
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

	for !window.ShouldClose() {
		glfw.PollEvents()
		frameCount++

		now := time.Now()
		deltaSeconds := float32(now.Sub(lastFrameTime).Seconds())
		lastFrameTime = now
		rotation += rotationSpeed * deltaSeconds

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
			if err := fpsOverlay.UpdateText(fmt.Sprintf("FPS: %.1f", fps)); err != nil {
				log.Printf("failed to update fps text: %v", err)
			}
		}

		gl.ClearColor(0.05, 0.05, 0.08, 1.0)
		gl.Clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT)
		gl.BindVertexArray(vao)
		gl.DrawArrays(gl.TRIANGLES, 0, int32(len(pyramidVertices)/9))

		fpsOverlay.Render(framebufferWidth, framebufferHeight)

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
